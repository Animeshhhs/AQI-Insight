import math
import random
import re
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="AQI Insight", page_icon="🌤️", layout="wide")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "city_day.csv"
EST_PATH = ROOT / "best_estimation_model.joblib"
FC_PATH = ROOT / "best_forecast_model.joblib"
CLF_PATH = ROOT / "best_category_model.joblib"  # optional; notebook currently does not save this model

POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
BINS = [-0.01, 50, 100, 200, 300, 400, np.inf]
LABELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
EDGES = [0, 50, 100, 200, 300, 400, 500]
SEASON_MAP = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Summer", 4: "Summer", 5: "Summer", 6: "Monsoon", 7: "Monsoon",
              8: "Monsoon", 9: "Monsoon", 10: "PostMonsoon", 11: "PostMonsoon"}

# Streamlit renamed use_container_width -> width="stretch" (1.50+). Pick whichever this install understands.
_m = re.match(r"(\d+)\.(\d+)", st.__version__)
STRETCH = {"width": "stretch"} if _m and (int(_m[1]), int(_m[2])) >= (1, 50) else {"use_container_width": True}

# ------------------------------------------------------------------ air-quality vocabulary
COLORS = {"Good": "#2fae6b", "Satisfactory": "#8cc152", "Moderate": "#f1c232",
          "Poor": "#f08a3c", "Very Poor": "#e04f4f", "Severe": "#94213f"}
PILL_TXT = {"Good": "#ffffff", "Satisfactory": "#1d2b0a", "Moderate": "#3a2c00",
            "Poor": "#ffffff", "Very Poor": "#ffffff", "Severe": "#ffffff"}
MIDPOINT = dict(zip(LABELS, [25, 75, 150, 250, 350, 450]))

UNITS = {p: "µg/m³" for p in POLLUTANTS}
UNITS["CO"] = "mg/m³"
WHO = {"PM2.5": 15, "PM10": 45, "NO2": 25, "SO2": 40, "CO": 4, "O3": 100}  # WHO 2021 daily guidelines
GROUPS = {"particulates": ["PM2.5", "PM10"],
          "gases": ["NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"],
          "organics": ["Benzene", "Toluene", "Xylene"]}

ADV = {
    "Good": dict(health="Minimal impact on health.",
                 mask=("Not needed", "Clean air, no protection required."),
                 out=("Go for it", "A great day for a run, a ride or football."),
                 vent=("Open the windows", "Let fresh air flow through the house.")),
    "Satisfactory": dict(health="Minor breathing discomfort for very sensitive people.",
                         mask=("Not needed", "Only unusually sensitive people may notice anything."),
                         out=("Fine for everyone", "Sensitive groups can enjoy it with a little care."),
                         vent=("Open the windows", "Good air for ventilating the home.")),
    "Moderate": dict(health="Breathing discomfort for people with lung or heart disease, children and older adults.",
                     mask=("Optional", "Consider a mask if you are in a sensitive group."),
                     out=("Take it easier", "Sensitive groups should limit long, hard outdoor exercise."),
                     vent=("Short bursts", "Ventilate briefly, away from rush hour and busy roads.")),
    "Poor": dict(health="Breathing discomfort for most people after prolonged exposure.",
                 mask=("N95 recommended", "Wear a well-fitted N95 for any time outdoors."),
                 out=("Avoid hard workouts", "Move exercise indoors; sensitive groups should stay in."),
                 vent=("Keep windows closed", "Run an air purifier if you have one.")),
    "Very Poor": dict(health="Respiratory illness likely on prolonged exposure.",
                      mask=("N95 outdoors", "Wear a fitted N95 whenever you step out."),
                      out=("Skip outdoor exercise", "Limit outdoor time to what you really need."),
                      vent=("Closed up, purifier on", "Seal gaps and run a purifier continuously.")),
    "Severe": dict(health="Affects healthy people and seriously affects those with existing illness.",
                   mask=("N95 at all times outside", "Surgical and cloth masks are not enough."),
                   out=("Stay indoors", "Avoid all outdoor exertion, children and elders especially."),
                   vent=("Sealed, purifier on high", "Avoid indoor smoke, incense and frying where you can.")),
}

# (pollutants, AQI history: today, lag1, lag2, lag7, roll7)
PRESETS = {
    "🌤️ Clean day": (dict(zip(POLLUTANTS, [12, 30, 4, 12, 14, 10, 0.4, 6, 25, 0.5, 1.0, 0.2])), (42, 45, 48, 52, 46)),
    "🏙️ Moderate urban": (dict(zip(POLLUTANTS, [60, 120, 15, 35, 35, 25, 1.0, 12, 40, 2.0, 5.0, 1.0])), (132, 128, 140, 125, 134)),
    "🌫️ Delhi winter smog": (dict(zip(POLLUTANTS, [260, 380, 60, 85, 110, 45, 3.5, 22, 30, 8.0, 20.0, 3.0])), (392, 371, 345, 310, 360)),
}
RECENT = "📍 This city's recent average"
AQI_KEYS = ["cur", "lag1", "lag2", "lag7", "roll7"]

CITY_COORDS = {
    "Ahmedabad": (23.0225, 72.5714), "Aizawl": (23.7271, 92.7176), "Amaravati": (16.5131, 80.5160),
    "Amritsar": (31.6340, 74.8723), "Bengaluru": (12.9716, 77.5946), "Bhopal": (23.2599, 77.4126),
    "Brajrajnagar": (21.8167, 83.9167), "Chandigarh": (30.7333, 76.7794), "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558), "Delhi": (28.6139, 77.2090), "Ernakulam": (9.9816, 76.2999),
    "Gurugram": (28.4595, 77.0266), "Guwahati": (26.1445, 91.7362), "Hyderabad": (17.3850, 78.4867),
    "Jaipur": (26.9124, 75.7873), "Jorapokhar": (23.7000, 86.4167), "Kochi": (9.9312, 76.2673),
    "Kolkata": (22.5726, 88.3639), "Lucknow": (26.8467, 80.9462), "Mumbai": (19.0760, 72.8777),
    "Patna": (25.5941, 85.1376), "Shillong": (25.5788, 91.8933), "Talcher": (20.9500, 85.2167),
    "Thiruvananthapuram": (8.5241, 76.9366), "Visakhapatnam": (17.6868, 83.2185),
}


# ------------------------------------------------------------------ weather themes
def _rng(seed):
    return random.Random(seed)


def clouds(n, color="rgba(255,255,255,.95)", top=(0, 50), w=(340, 620), op=(.55, .95), dur=(90, 170), seed=1):
    r, out = _rng(seed), []
    for _ in range(n):
        wd = r.randint(*w)
        out.append(f'<i class="cloud" style="--c:{color};top:{r.uniform(*top):.0f}%;width:{wd}px;height:{int(wd * .34)}px;'
                   f'opacity:{r.uniform(*op):.2f};animation-duration:{r.randint(*dur)}s;animation-delay:-{r.randint(0, dur[1])}s"></i>')
    return "".join(out)


def bands(n, color, top=(10, 90), seed=2):
    r, out = _rng(seed), []
    for i in range(n):
        out.append(f'<i class="band" style="--c:{color};top:{top[0] + (top[1] - top[0]) * i / max(n - 1, 1):.0f}%;height:{r.randint(150, 260)}px;'
                   f'animation-duration:{r.randint(26, 50)}s;animation-delay:-{r.randint(0, 30)}s"></i>')
    return "".join(out)


def drops(n, heavy=False, seed=7):
    r, out = _rng(seed), []
    for _ in range(n):
        dur = r.uniform(.5, 1.0) if heavy else r.uniform(.9, 1.7)
        out.append(f'<i class="drop" style="left:{r.uniform(0, 105):.1f}%;height:{r.randint(40, 95)}px;opacity:{r.uniform(.2, .65):.2f};'
                   f'animation-duration:{dur:.2f}s;animation-delay:-{r.uniform(0, 2):.2f}s;filter:blur({r.choice([0, 0, .6, 1.4])}px)"></i>')
    return "".join(out)


def fallers(n, kind, colors, size, dur, seed=3, drift=(-70, 110)):
    r, out = _rng(seed), []
    for _ in range(n):
        s = r.uniform(*size)
        out.append(f'<i class="fl {kind}" style="left:{r.uniform(-5, 100):.1f}%;width:{s:.1f}px;height:{s:.1f}px;background:{r.choice(colors)};'
                   f'--dx:{r.randint(*drift)}px;--rot:{r.randint(-540, 540)}deg;animation-duration:{r.uniform(*dur):.1f}s;'
                   f'animation-delay:-{r.uniform(0, dur[1]):.1f}s;opacity:{r.uniform(.55, .95):.2f}"></i>')
    return "".join(out)


def dust(n, color, seed=5):
    r, out = _rng(seed), []
    for _ in range(n):
        s = r.uniform(2, 6)
        out.append(f'<i class="mote" style="left:{r.uniform(0, 100):.0f}%;top:{r.uniform(0, 100):.0f}%;width:{s:.1f}px;height:{s:.1f}px;background:{color};'
                   f'--dx:{r.randint(-90, 90)}px;--dy:{r.randint(-60, 60)}px;animation-duration:{r.randint(14, 30)}s;animation-delay:-{r.randint(0, 20)}s"></i>')
    return "".join(out)


def stars(n, seed=4):
    r, out = _rng(seed), []
    for _ in range(n):
        s = r.uniform(1, 3)
        out.append(f'<i class="star" style="left:{r.uniform(0, 100):.1f}%;top:{r.uniform(0, 75):.1f}%;width:{s:.1f}px;height:{s:.1f}px;'
                   f'animation-duration:{r.uniform(2, 5):.1f}s;animation-delay:-{r.uniform(0, 5):.1f}s"></i>')
    return "".join(out)


SUN = '<i class="rays"></i><i class="sun"></i>'
LOW_SUN = ('<i class="sun" style="top:auto;right:auto;bottom:-170px;left:50%;margin-left:-210px;width:420px;height:420px;'
           'background:radial-gradient(circle,#fff1c9 0%,#ffc971 34%,rgba(255,140,90,.55) 58%,rgba(255,140,90,0) 72%)"></i>')


def _theme(dark, **kw):
    base = dict(
        glass="rgba(255,255,255,.10)" if dark else "rgba(255,255,255,.30)",
        glass2="rgba(255,255,255,.19)" if dark else "rgba(255,255,255,.50)",
        edge="rgba(255,255,255,.24)" if dark else "rgba(255,255,255,.70)",
        shadow="rgba(0,0,0,.32)" if dark else "rgba(25,55,85,.16)",
        pop="rgba(22,34,48,.92)" if dark else "rgba(248,252,255,.92)",
        grid="rgba(255,255,255,.14)" if dark else "rgba(20,40,60,.12)",
        ok="#8fe3b4" if dark else "#14724a", warn="#ffb27a" if dark else "#b3470f",
        map_style="carto-darkmatter" if dark else "carto-positron", dark=dark)
    base.update(kw)
    return base


THEMES = {
    "Sunny": _theme(False, icon="☀️", bg="linear-gradient(180deg,#46aeea 0%,#86caf2 50%,#d3ecfb 100%)",
                    ink="#0c2a40", soft="#2f5570", accent="#ff9f1c", acg="rgba(255,172,52,.66)", aink="#3b2100",
                    layers=SUN + clouds(5, seed=11, top=(5, 60))),
    "Spring bloom": _theme(False, icon="🌸", bg="linear-gradient(170deg,#fde2e9 0%,#fdeede 38%,#d9efcd 100%)",
                           ink="#33262c", soft="#6a5560", accent="#ee7a9d", acg="rgba(240,134,164,.62)", aink="#3a1220",
                           layers='<i class="sun" style="background:radial-gradient(circle,#fffbe6,rgba(255,236,170,.55) 45%,rgba(255,236,170,0) 70%)"></i>'
                                  + clouds(3, "rgba(255,255,255,.8)", seed=12, top=(0, 40))
                                  + fallers(34, "petal", ["#f9b4c8", "#fbd0dc", "#ffffff", "#f6a1bb"], (9, 18), (10, 20), seed=13)),
    "Autumn": _theme(False, icon="🍂", bg="linear-gradient(175deg,#f8cf8a 0%,#e9a05a 46%,#c9733d 100%)",
                     ink="#2e170a", soft="#5e3519", accent="#b8431a", acg="rgba(190,72,32,.58)", aink="#fff4e8",
                     layers='<i class="sun" style="background:radial-gradient(circle,#fff0c4,rgba(255,196,100,.5) 48%,rgba(255,196,100,0) 70%)"></i>'
                            + clouds(3, "rgba(255,240,215,.55)", seed=14, top=(0, 35))
                            + fallers(30, "leaf", ["#b8431a", "#e07b00", "#f2a900", "#8c3b1b", "#cf5a1c"], (14, 26), (9, 17), seed=15)),
    "Rain": _theme(True, icon="🌧️", bg="linear-gradient(180deg,#334b5f 0%,#56748a 55%,#86a2b3 100%)",
                   ink="#f1f7fb", soft="#c3d4df", accent="#7cc4e8", acg="rgba(124,196,232,.36)", aink="#f1f7fb",
                   layers=clouds(5, "rgba(190,205,215,.55)", seed=16, top=(0, 35), op=(.5, .9))
                          + bands(2, "rgba(190,205,215,.32)", top=(55, 85), seed=17) + drops(120)),
    "Thunderstorm": _theme(True, icon="⛈️", bg="linear-gradient(180deg,#161f2b 0%,#2a3a4d 55%,#43566b 100%)",
                           ink="#eef3f8", soft="#b3c1cf", accent="#ffd45c", acg="rgba(255,212,92,.28)", aink="#fff6d6",
                           layers=clouds(6, "rgba(80,95,115,.8)", seed=18, top=(0, 30), op=(.6, 1)) + drops(170, heavy=True, seed=19)
                                  + '<i class="flash"></i>'),
    "Overcast": _theme(False, icon="☁️", bg="linear-gradient(180deg,#a9b6c2 0%,#cdd6dd 55%,#e6ebef 100%)",
                       ink="#1d2a35", soft="#455666", accent="#4f8fb8", acg="rgba(92,152,192,.5)", aink="#0e2433",
                       layers=clouds(6, "rgba(255,255,255,.85)", seed=20, top=(0, 70)) + clouds(3, "rgba(120,135,150,.45)", seed=21, top=(0, 45))),
    "Winter fog": _theme(False, icon="🌫️", bg="linear-gradient(180deg,#d8e0de 0%,#c5d0cd 50%,#e6ecea 100%)",
                         ink="#1f2e2c", soft="#4a5f5b", accent="#5f9a8f", acg="rgba(95,154,143,.5)", aink="#10302b",
                         layers=bands(6, "rgba(255,255,255,.7)", seed=22)),
    "Smog haze": _theme(False, icon="🏭", bg="linear-gradient(180deg,#b7a78b 0%,#cbbb9d 50%,#a69377 100%)",
                        ink="#2a2113", soft="#5a4a31", accent="#8a5a2b", acg="rgba(138,90,43,.52)", aink="#fff3df",
                        layers=bands(5, "rgba(214,196,160,.65)", seed=23) + dust(46, "rgba(110,90,60,.4)")),
    "Snow": _theme(False, icon="❄️", bg="linear-gradient(180deg,#a8c6e2 0%,#cfe2f1 50%,#eef5fa 100%)",
                   ink="#12304a", soft="#3d607d", accent="#3d9be0", acg="rgba(70,160,226,.5)", aink="#08263d",
                   layers=clouds(3, "rgba(255,255,255,.7)", seed=24, top=(0, 30)) + fallers(70, "snow", ["#ffffff"], (3, 9), (8, 16), seed=25, drift=(-40, 60))),
    "Clear night": _theme(True, icon="🌙", bg="linear-gradient(180deg,#071a33 0%,#0f2f56 55%,#1b4a78 100%)",
                          ink="#e9f1fb", soft="#a9c0d8", accent="#f5d36a", acg="rgba(245,211,106,.30)", aink="#fff4cc",
                          layers='<i class="moon"></i>' + stars(90)),
    "Sunset": _theme(False, icon="🌇", bg="linear-gradient(180deg,#f58a6b 0%,#fbb57d 38%,#fbd9a0 68%,#9cc3dd 100%)",
                     ink="#33170f", soft="#6a3a28", accent="#e0522d", acg="rgba(224,82,45,.54)", aink="#fff1e6",
                     layers=LOW_SUN + clouds(4, "rgba(255,225,200,.8)", seed=26, top=(5, 55))),
}
AUTO = "Auto (follows the air)"
AIR_THEME = {"Good": "Sunny", "Satisfactory": "Spring bloom", "Moderate": "Overcast",
             "Poor": "Winter fog", "Very Poor": "Smog haze", "Severe": "Smog haze"}
SEASON_THEME = {1: "Winter fog", 2: "Spring bloom", 3: "Spring bloom", 4: "Sunny", 5: "Sunny", 6: "Rain", 7: "Rain",
                8: "Rain", 9: "Rain", 10: "Autumn", 11: "Autumn", 12: "Winter fog"}

BASE_CSS = """
.stApp{background:var(--bg);background-attachment:fixed;color:var(--ink);font-family:'DM Sans',system-ui,sans-serif}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:transparent}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stMain"]{position:relative;z-index:1}
.block-container{max-width:1380px;padding:2rem 2.2rem 4rem}
[data-testid="stElementContainer"]:has(.wx),.element-container:has(.wx){position:absolute;height:0;margin:0;padding:0}

h1,h2,h3,h4{font-family:'Fraunces',Georgia,serif!important;color:var(--ink)!important;letter-spacing:-.01em}
.stApp p,.stApp li,.stApp label,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stWidgetLabel"] *{color:var(--ink)}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] *{color:var(--soft)}
hr{border-color:var(--edge)!important}

/* ---------- weather layers ---------- */
.wx{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden}
.wx *{position:absolute;display:block}
.sun{top:-120px;right:130px;width:280px;height:280px;border-radius:50%;
  background:radial-gradient(circle,#fffbe0 0%,#ffe98a 28%,rgba(255,210,90,.55) 52%,rgba(255,200,80,0) 70%);animation:pulse 7s ease-in-out infinite alternate}
.rays{top:-330px;right:-80px;width:700px;height:700px;border-radius:50%;
  background:repeating-conic-gradient(from 0deg,rgba(255,248,210,.42) 0 5deg,transparent 5deg 16deg);
  -webkit-mask-image:radial-gradient(circle,#000 0%,transparent 70%);mask-image:radial-gradient(circle,#000 0%,transparent 70%);animation:spin 120s linear infinite}
.moon{top:8%;right:10%;width:92px;height:92px;border-radius:50%;
  background:radial-gradient(circle at 35% 35%,#fffdf0,#f3e7b5 60%,#d9c98a);box-shadow:0 0 70px 24px rgba(255,244,196,.28)}
.star{border-radius:50%;background:#fff;animation:twinkle ease-in-out infinite}
.cloud{left:-40vw;border-radius:50%;background:radial-gradient(ellipse at center,var(--c) 0%,rgba(255,255,255,0) 68%);filter:blur(10px);animation:drift linear infinite}
.band{left:-20vw;width:140vw;background:linear-gradient(90deg,transparent,var(--c) 30%,var(--c) 70%,transparent);filter:blur(30px);animation:sway ease-in-out infinite alternate}
.drop{top:-110px;width:1.5px;background:linear-gradient(to bottom,rgba(255,255,255,0),rgba(255,255,255,.85));animation:rain linear infinite}
.fl{top:-8vh;animation:fall linear infinite;will-change:transform}
.fl.leaf{border-radius:0 100% 0 100%}
.fl.petal{border-radius:100% 0 100% 0}
.fl.snow{border-radius:50%;filter:blur(.4px)}
.mote{border-radius:50%;filter:blur(1px);animation:floaty ease-in-out infinite alternate}
.flash{inset:0;background:rgba(255,255,255,.6);opacity:0;animation:flash 9s infinite}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes pulse{to{transform:scale(1.07)}}
@keyframes twinkle{0%,100%{opacity:.25}50%{opacity:1}}
@keyframes drift{to{transform:translateX(185vw)}}
@keyframes sway{from{transform:translateX(-6vw)}to{transform:translateX(8vw)}}
@keyframes rain{from{transform:translate3d(0,-10vh,0) rotate(9deg)}to{transform:translate3d(-12vh,118vh,0) rotate(9deg)}}
@keyframes fall{from{transform:translate3d(0,0,0) rotate(0deg)}to{transform:translate3d(var(--dx),112vh,0) rotate(var(--rot))}}
@keyframes floaty{to{transform:translate(var(--dx),var(--dy))}}
@keyframes flash{0%,90%,100%{opacity:0}91%{opacity:.75}92%{opacity:.05}93.5%{opacity:.55}96%{opacity:0}}

/* ---------- glass surfaces ---------- */
[data-testid="stSidebar"]{z-index:3;background:var(--glass);backdrop-filter:blur(24px) saturate(150%);-webkit-backdrop-filter:blur(24px) saturate(150%);border-right:1px solid var(--edge)}
[data-testid="stSidebar"]>div{background:transparent}
.side-brand{font-family:'Fraunces',Georgia,serif;font-size:1.7rem;font-weight:700;line-height:1.1;margin:.2rem 0 .1rem}

.hero,.gauge-card,.city-card,.glass-note{background:var(--glass);border:1px solid var(--edge);backdrop-filter:blur(22px) saturate(150%);-webkit-backdrop-filter:blur(22px) saturate(150%);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.55),0 22px 56px var(--shadow)}
.hero{padding:2rem 2.2rem 2.1rem;border-radius:34px;margin-bottom:1.5rem}
.hero h1{font-size:clamp(2.3rem,4.2vw,3.5rem);line-height:1.04;margin:.7rem 0 .55rem;font-weight:700}
.hero p{max-width:58ch;color:var(--soft);font-size:1.06rem;margin:0}
.sky-chip{display:inline-flex;align-items:center;gap:.45rem;padding:.35rem .85rem;border-radius:999px;background:var(--glass2);border:1px solid var(--edge);font-size:.85rem;font-weight:500}

[class*="st-key-glass"]{background:var(--glass)!important;border:1px solid var(--edge)!important;border-radius:26px!important;padding:1.1rem 1.25rem!important;
  backdrop-filter:blur(18px) saturate(150%);-webkit-backdrop-filter:blur(18px) saturate(150%);box-shadow:inset 0 1px 0 rgba(255,255,255,.5),0 14px 40px var(--shadow)}
[data-testid="stExpander"]{background:var(--glass);border:1px solid var(--edge)!important;border-radius:22px!important;overflow:hidden;
  backdrop-filter:blur(16px) saturate(150%);-webkit-backdrop-filter:blur(16px) saturate(150%);box-shadow:inset 0 1px 0 rgba(255,255,255,.45),0 10px 30px var(--shadow)}
[data-testid="stExpander"] details{border:none!important}
[data-testid="stExpander"] summary,[data-testid="stExpander"] details,[data-testid="stExpanderDetails"]{background:transparent!important;color:var(--ink)!important}
[data-testid="stExpander"] summary *{background:transparent!important;color:var(--ink)!important}
[data-testid="stExpander"] summary{font-weight:600}
.stApp input::placeholder{color:var(--soft)!important;-webkit-text-fill-color:var(--soft)!important}
[data-baseweb="calendar"] *{background-color:transparent!important;color:var(--ink)!important}
[data-baseweb="calendar"] [aria-selected="true"],[data-baseweb="calendar"] [aria-selected="true"] *{background-color:var(--accent)!important;color:var(--aink)!important;border-radius:50%}
[data-testid="stMetric"]{background:var(--glass);border:1px solid var(--edge);border-radius:24px;padding:16px 20px;backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.45),0 10px 30px var(--shadow)}
[data-testid="stPlotlyChart"]{background:var(--glass);border:1px solid var(--edge);border-radius:28px;padding:8px;overflow:hidden;
  backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);box-shadow:inset 0 1px 0 rgba(255,255,255,.45),0 14px 40px var(--shadow)}
[data-testid="stAlert"]{background:var(--glass)!important;border:1px solid var(--edge);border-radius:20px;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px)}
[data-testid="stDataFrame"]{border-radius:22px;overflow:hidden;border:1px solid var(--edge);box-shadow:0 10px 30px var(--shadow)}

/* ---------- glass controls ---------- */
.stApp .stButton button,.stApp .stDownloadButton button{background:var(--glass);color:var(--ink);border:1px solid var(--edge);border-radius:999px;padding:.55rem 1.2rem;font-weight:600;
  backdrop-filter:blur(14px) saturate(160%);-webkit-backdrop-filter:blur(14px) saturate(160%);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.6),0 8px 22px var(--shadow);transition:transform .18s ease,background .18s ease,box-shadow .18s ease}
.stApp .stButton button:hover,.stApp .stDownloadButton button:hover{background:var(--glass2);color:var(--ink);border-color:var(--edge);transform:translateY(-2px);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.7),0 14px 30px var(--shadow)}
.stApp .stButton button:active,.stApp .stDownloadButton button:active{transform:translateY(0) scale(.99)}
.stApp .stButton button:focus-visible,.stApp .stDownloadButton button:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
.stApp .stButton button p,.stApp .stDownloadButton button p{color:inherit}
.stApp .stButton button[kind="primary"],.stApp .stButton button[data-testid="stBaseButton-primary"]{background:var(--acg);border-color:var(--accent);color:var(--aink)}
.stApp .stButton button[kind="primary"]:hover,.stApp .stButton button[data-testid="stBaseButton-primary"]:hover{background:var(--acg);color:var(--aink);filter:saturate(1.2) brightness(1.05)}

[data-testid="stNumberInput"] *,[data-testid="stSelectbox"] *,[data-testid="stDateInput"] *,[data-testid="stTextInput"] *{background-color:transparent!important}
.stApp [data-baseweb="input"],.stApp [data-baseweb="select"]>div,.stApp [data-baseweb="textarea"]{background:var(--glass2)!important;border:1px solid var(--edge)!important;border-radius:16px!important;
  backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);box-shadow:inset 0 1px 0 rgba(255,255,255,.35)}
.stApp [data-baseweb="base-input"]{background:transparent!important;border:none!important}
.stApp input{color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important;background:transparent!important}
.stApp [data-baseweb="select"] *{color:var(--ink)}
[data-testid="stNumberInput"] button{background:transparent!important;color:var(--ink)!important;border:none!important}
[data-baseweb="popover"] ul,[data-baseweb="popover"] [data-baseweb="menu"],[data-baseweb="popover"] [data-baseweb="calendar"]{background:var(--pop)!important;border-radius:16px;backdrop-filter:blur(22px);-webkit-backdrop-filter:blur(22px)}
[data-baseweb="popover"] li,[data-baseweb="popover"] li *{color:var(--ink)!important}
[data-baseweb="popover"] li:hover{background:var(--glass2)!important}
[data-baseweb="slider"] div[role="slider"]{background:var(--accent)!important;box-shadow:0 0 0 6px var(--acg)}

[role="radiogroup"]{gap:.4rem}
[role="radiogroup"] label{background:var(--glass);border:1px solid var(--edge);border-radius:999px;padding:.5rem 1.05rem;backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
  transition:background .18s ease,transform .18s ease,box-shadow .18s ease;box-shadow:inset 0 1px 0 rgba(255,255,255,.45)}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%}
[role="radiogroup"] label>div:first-child{display:none}
[role="radiogroup"] label:hover{background:var(--glass2);transform:translateX(2px)}
[role="radiogroup"] label:has(input:checked){background:var(--acg);border-color:var(--accent);box-shadow:inset 0 1px 0 rgba(255,255,255,.55),0 8px 22px var(--shadow)}
[role="radiogroup"] label:has(input:checked) *{color:var(--aink)!important;font-weight:700}

/* ---------- gauge ---------- */
.gauge-card{padding:1.5rem 1.2rem 1.5rem;border-radius:34px;text-align:center}
.gauge-title{font-family:'Fraunces',Georgia,serif;font-size:1.25rem;font-weight:700}
.gauge-sub{color:var(--soft);font-size:.9rem;min-height:1.3rem}
.gauge-card svg{width:100%;max-width:400px;height:auto;overflow:visible;margin-top:.5rem}
.gauge-num{font-family:'Fraunces',Georgia,serif;font-size:3.8rem;font-weight:700;line-height:1;margin-top:-.2rem}
.gauge-pill{display:inline-block;margin-top:.6rem;padding:.4rem 1.1rem;border-radius:999px;font-weight:700;box-shadow:0 6px 18px var(--shadow)}
.gauge-idle{margin-top:.7rem;color:var(--soft)}
.needle{transform-origin:150px 150px;transform-box:view-box;transform:rotate(var(--a));animation:sweep 1.8s cubic-bezier(.3,1.35,.5,1) both}
.needle.idle{animation:none}
@keyframes sweep{from{transform:rotate(-90deg)}to{transform:rotate(var(--a))}}

.chip{display:inline-flex;align-items:center;gap:.4rem;margin-top:.9rem;padding:.4rem .95rem;border-radius:999px;background:var(--glass);border:1px solid var(--edge);
  backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);font-weight:600;font-size:.92rem}

.adv{display:flex;flex-direction:column;gap:.7rem;margin-top:1rem}
.adv .a{display:grid;grid-template-columns:auto 1fr;gap:.9rem;align-items:center;padding:.85rem 1.1rem;border-radius:24px;background:var(--glass);border:1px solid var(--edge);
  backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);box-shadow:inset 0 1px 0 rgba(255,255,255,.45),0 10px 28px var(--shadow)}
.adv .e{font-size:1.7rem;width:2.6rem;height:2.6rem;display:grid;place-items:center;border-radius:50%;background:var(--glass2)}
.adv b{display:block;font-size:.8rem;font-weight:500;color:var(--soft)}
.adv span{display:block;font-weight:700}
.adv small{display:block;color:var(--soft);line-height:1.35;margin-top:.1rem}
.glass-note{margin-top:.8rem;padding:.8rem 1.1rem;border-radius:20px;font-size:.92rem;display:flex;gap:.7rem;align-items:center}
.glass-note i{flex:none;width:.7rem;height:.7rem;border-radius:50%}

.gl{font-size:.78rem;margin:-.55rem 0 .7rem .2rem;color:var(--soft)}
.gl.ok{color:var(--ok)}.gl.hi{color:var(--warn)}

.city-card{padding:1.3rem 1.2rem;border-radius:30px;text-align:center}
.city-card .kv{display:flex;justify-content:space-between;padding:.45rem .3rem;border-top:1px solid var(--edge);font-size:.92rem}
.city-card .kv span{color:var(--soft)}

@media (prefers-reduced-motion:reduce){.wx *{animation:none!important}.needle{animation:none}}
@media (max-width:760px){.block-container{padding:1.2rem 1rem 3rem}.hero{padding:1.4rem 1.3rem}}
"""


def apply_theme(t):
    root = (f":root{{color-scheme:{'dark' if t['dark'] else 'light'};--bg:{t['bg']};--ink:{t['ink']};--soft:{t['soft']};--glass:{t['glass']};--glass2:{t['glass2']};--edge:{t['edge']};"
            f"--shadow:{t['shadow']};--pop:{t['pop']};--accent:{t['accent']};--acg:{t['acg']};--aink:{t['aink']};--ok:{t['ok']};--warn:{t['warn']}}}")
    fonts = ("@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700"
             "&family=Fraunces:opsz,wght@9..144,500;9..144,700&display=swap');")
    st.markdown(f"<style>{fonts}{root}{BASE_CSS}</style><div class='wx'>{t['layers']}</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ data + models
@st.cache_resource
def load_models():
    missing = [p.name for p in [EST_PATH, FC_PATH] if not p.exists()]
    if missing:
        return None, None, None, missing
    a = joblib.load(EST_PATH)
    b = joblib.load(FC_PATH)
    c = joblib.load(CLF_PATH) if CLF_PATH.exists() else None
    return a, b, c, []


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None
    d = pd.read_csv(DATA_PATH)
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    return d


def category(v):
    return str(pd.cut([float(v)], bins=BINS, labels=LABELS)[0])


def make_features(bundle, city, d, pollutant_values, current_aqi=None, lag1=None, lag2=None, lag7=None, roll7=None):
    """Build a single row in exactly the saved bundle's feature order."""
    features = list(bundle["features"])
    month = d.month
    vals = {p: float(pollutant_values.get(p, 0.0)) for p in POLLUTANTS}
    vals.update({"Month_sin": np.sin(2 * np.pi * month / 12), "Month_cos": np.cos(2 * np.pi * month / 12), "DayOfWeek": d.weekday()})
    season = SEASON_MAP[month]
    vals.update({f"Season_{s}": int(season == s) for s in ["Winter", "Summer", "Monsoon", "PostMonsoon"]})
    for f in features:
        if f.startswith("City_"):
            vals[f] = int(f == f"City_{city}")
    if current_aqi is not None:
        vals.update({"AQI": float(current_aqi), "AQI_lag1": float(lag1), "AQI_lag2": float(lag2), "AQI_lag7": float(lag7), "AQI_roll7": float(roll7)})
    return pd.DataFrame([{f: vals.get(f, 0.0) for f in features}], columns=features)


# ------------------------------------------------------------------ UI building blocks
def glass(key):
    try:
        return st.container(border=True, key=f"glass_{key}")
    except TypeError:  # very old Streamlit without container keys
        return st.container(border=True)


def show_plot(fig, **kw):
    return st.plotly_chart(fig, **STRETCH, **kw)


def style_fig(fig, h=420):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="DM Sans, system-ui, sans-serif", color=T["ink"]),
                      title_font=dict(family="Fraunces, Georgia, serif", size=18, color=T["ink"]),
                      margin=dict(l=12, r=12, t=52, b=12))
    fig.update_xaxes(gridcolor=T["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=T["grid"], zeroline=False)
    return fig


def _pt(v, r=118):
    th = math.pi * (1 - min(max(v, 0), 500) / 500)
    return 150 + r * math.cos(th), 150 - r * math.sin(th)


def _arc(a, b):
    x1, y1 = _pt(a + (2 if a > 0 else 0))
    x2, y2 = _pt(b - (2 if b < 500 else 0))
    return f"M{x1:.2f} {y1:.2f} A118 118 0 0 1 {x2:.2f} {y2:.2f}"


def gauge_html(value, title, sub="", big=None, needle_at=None):
    """Radial AQI gauge: six CPCB bands and a needle that sweeps to the reading."""
    idx = LABELS.index(category(value)) if value is not None else None
    segs = "".join(
        f'<path d="{_arc(a, b)}" stroke="{COLORS[LABELS[i]]}" stroke-width="20" fill="none" opacity="{1 if idx is None or i == idx else .28}"/>'
        for i, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:])))
    ticks = ""
    for e in EDGES:
        x, y = _pt(e, 138)
        ticks += f'<text x="{x:.1f}" y="{y + 3:.1f}" text-anchor="middle" font-size="9" style="fill:var(--soft)">{e}</text>'
    at = needle_at if needle_at is not None else value
    angle = -90 + 180 * min(max(at, 0), 500) / 500 if at is not None else -90
    needle = (f'<g class="needle{" idle" if at is None else ""}" style="--a:{angle:.1f}deg">'
              '<path d="M147 152 L150 52 L153 152 Z" style="fill:var(--ink)"/>'
              '<circle cx="150" cy="150" r="10" style="fill:var(--ink)"/><circle cx="150" cy="150" r="4" fill="#fff" fill-opacity=".85"/></g>')
    num = big if big is not None else (f"{value:.0f}" if value is not None else "—")
    if value is not None:
        c = category(value)
        foot = f'<span class="gauge-pill" style="background:{COLORS[c]};color:{PILL_TXT[c]}">{c}</span>'
    else:
        foot = '<div class="gauge-idle">Waiting for readings</div>'
    return (f'<div class="gauge-card"><div class="gauge-title">{title}</div><div class="gauge-sub">{sub}</div>'
            f'<svg viewBox="0 0 300 172" role="img" aria-label="AQI gauge">{segs}{ticks}{needle}</svg>'
            f'<div class="gauge-num">{num}</div>{foot}</div>')


def advisory_html(cat):
    a = ADV[cat]
    rows = [("😷", "Mask", a["mask"]), ("🏃", "Outdoor activity", a["out"]), ("🏠", "Ventilation", a["vent"])]
    cards = "".join(f'<div class="a"><div class="e">{e}</div><div><b>{t}</b><span>{h}</span><small>{d}</small></div></div>' for e, t, (h, d) in rows)
    note = f'<div class="glass-note"><i style="background:{COLORS[cat]}"></i><div>{a["health"]}</div></div>'
    return f'<div class="adv">{cards}</div>{note}'


def render_result(value, title, sub, big=None, needle_at=None, extra=""):
    st.markdown(gauge_html(value, title, sub, big, needle_at), unsafe_allow_html=True)
    if value is not None:
        if extra:
            st.markdown(extra, unsafe_allow_html=True)
        st.markdown(advisory_html(category(value)), unsafe_allow_html=True)


# ------------------------------------------------------------------ inputs: presets + grouped pollutant cards
def init_inputs(prefix, with_aqi=False):
    for p in all_poll:
        st.session_state.setdefault(f"{prefix}_{p}", MED[p])
    if with_aqi:
        for k, v in zip(AQI_KEYS, (150.0, 145.0, 140.0, 155.0, 150.0)):
            st.session_state.setdefault(f"{prefix}_{k}", v)


def recent_profile(city):
    v = df[df["City"] == city].sort_values("Date")
    last = v.tail(30)
    vals = {}
    for p in all_poll:
        if last[p].notna().any():
            vals[p] = float(last[p].mean())
        elif v[p].notna().any():
            vals[p] = float(v[p].mean())
        else:
            vals[p] = MED[p]
    s = v["AQI"].dropna()
    hist = (s.iloc[-1], s.iloc[-2], s.iloc[-3], s.iloc[-8], s.iloc[-7:].mean()) if len(s) >= 8 else None
    return {k: round(x, 2) for k, x in vals.items()}, hist


def apply_preset(prefix, name, city_key, with_aqi):
    vals, hist = recent_profile(st.session_state.get(city_key)) if name == RECENT else PRESETS[name]
    for p in all_poll:
        st.session_state[f"{prefix}_{p}"] = float(vals.get(p, MED[p]))
    if with_aqi and hist is not None:
        for k, v in zip(AQI_KEYS, hist):
            st.session_state[f"{prefix}_{k}"] = float(v)


def preset_bar(prefix, city_key, with_aqi=False):
    st.caption("Quick start: load a typical day, then tweak anything you like.")
    names = list(PRESETS) + [RECENT]
    for row in (names[:2], names[2:]):
        cols = st.columns(2)
        for c, n in zip(cols, row):
            c.button(n, key=f"{prefix}_pre_{names.index(n)}", on_click=apply_preset, args=(prefix, n, city_key, with_aqi), **STRETCH)


def _field(col, prefix, p, vals):
    vals[p] = col.number_input(f"{p} ({UNITS[p]})", min_value=0.0, step=0.1, format="%.2f", key=f"{prefix}_{p}")
    g = WHO.get(p)
    if g:
        r = vals[p] / g
        col.markdown(f"<div class='gl {'ok' if r <= 1 else 'hi'}'>{'Under' if r <= 1 else f'{r:.1f}× over'} the WHO daily guideline of {g}</div>", unsafe_allow_html=True)
    else:
        col.markdown("<div class='gl'>No WHO daily guideline</div>", unsafe_allow_html=True)


def pollutant_inputs(prefix):
    vals = {}
    with glass(f"{prefix}_part"):
        st.markdown("#### Particulates")
        st.caption("The two readings that move AQI the most.")
        cols = st.columns(2)
        for c, p in zip(cols, GROUPS["particulates"]):
            if p in all_poll:
                _field(c, prefix, p, vals)
    with st.expander("Gases"):
        cols = st.columns(3)
        for i, p in enumerate([g for g in GROUPS["gases"] if g in all_poll]):
            _field(cols[i % 3], prefix, p, vals)
    with st.expander("Volatile organic compounds"):
        cols = st.columns(3)
        for i, p in enumerate([g for g in GROUPS["organics"] if g in all_poll]):
            _field(cols[i % 3], prefix, p, vals)
    return vals


# ------------------------------------------------------------------ pages
def page_overview():
    st.markdown("## India's air, city by city")
    valid = df.dropna(subset=["AQI"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Cities", len(cities))
    c3.metric("Average AQI", f"{valid.AQI.mean():.1f}")
    c4.metric("Median AQI", f"{valid.AQI.median():.1f}")

    st.markdown("### Map")
    mode = st.radio("Show", ["Average AQI", "Latest reading", "Worst day"], horizontal=True, label_visibility="collapsed")
    g = valid.sort_values("Date").groupby("City")["AQI"]
    stat = {"Average AQI": g.mean(), "Latest reading": g.last(), "Worst day": g.max()}[mode]
    frame = stat.rename("Value").reset_index()
    frame["lat"] = frame["City"].map(lambda c: CITY_COORDS.get(c, (None, None))[0])
    frame["lon"] = frame["City"].map(lambda c: CITY_COORDS.get(c, (None, None))[1])
    frame = frame.dropna(subset=["lat", "lon"])
    frame["Category"] = frame["Value"].map(category)
    frame["Size"] = frame["Value"].clip(lower=25)

    kw = dict(lat="lat", lon="lon", size="Size", size_max=34, zoom=3.5, center=dict(lat=22.8, lon=80.5), color="Category",
              color_discrete_map=COLORS, category_orders={"Category": LABELS}, hover_name="City", custom_data=["City"],
              hover_data={"Value": ":.0f", "Size": False, "lat": False, "lon": False, "Category": True}, opacity=.85)
    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(frame, map_style=T["map_style"], **kw)
    else:
        fig = px.scatter_mapbox(frame, mapbox_style=T["map_style"], **kw)
    fig.update_layout(height=580, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(title_text="", bgcolor=T["pop"], font=dict(color=T["ink"]), x=0.01, y=0.99))

    left, right = st.columns([2.3, 1], gap="large")
    with left:
        pts = []
        try:
            ev = show_plot(fig, on_select="rerun", selection_mode="points", key="aqi_map")
            pts = ev.selection.points
        except (AttributeError, TypeError, KeyError):
            pass
        if pts:
            cd = pts[0].get("customdata") or [pts[0].get("hovertext")]
            if cd and cd[0] in set(frame["City"]):
                st.session_state["map_city"] = cd[0]
        st.caption("Click a bubble to open that city.")
    with right:
        city = st.session_state.get("map_city")
        if city not in set(frame["City"]):
            city = frame.sort_values("Value", ascending=False)["City"].iloc[0]
        row = frame[frame.City == city].iloc[0]
        cv = valid[valid.City == city]
        cat = row["Category"]
        st.markdown(
            f'<div class="city-card"><div class="gauge-title">{city}</div><div class="gauge-sub">{mode}</div>'
            f'<div class="gauge-num">{row["Value"]:.0f}</div>'
            f'<span class="gauge-pill" style="background:{COLORS[cat]};color:{PILL_TXT[cat]}">{cat}</span>'
            f'<div style="height:.9rem"></div>'
            f'<div class="kv"><span>Average</span><b>{cv.AQI.mean():.0f}</b></div>'
            f'<div class="kv"><span>Worst day</span><b>{cv.AQI.max():.0f}</b></div>'
            f'<div class="kv"><span>Best day</span><b>{cv.AQI.min():.0f}</b></div>'
            f'<div class="kv"><span>Readings</span><b>{len(cv):,}</b></div></div>', unsafe_allow_html=True)

    st.markdown("### Trend")
    pick = st.selectbox("City", ["All cities"] + cities, key="overview_city")
    view = valid if pick == "All cities" else valid[valid.City == pick]
    trend = view.groupby("Date", as_index=False).AQI.mean()
    fig = px.line(trend, x="Date", y="AQI", title=f"Daily average AQI, {pick}")
    fig.update_traces(line=dict(color=T["accent"], width=2))
    show_plot(style_fig(fig))

    st.markdown("### Most polluted cities")
    rank = valid.groupby("City", as_index=False).AQI.mean().sort_values("AQI", ascending=False).head(12)
    rank["Category"] = rank["AQI"].map(category)
    fig = px.bar(rank, x="AQI", y="City", orientation="h", color="Category", color_discrete_map=COLORS,
                 category_orders={"Category": LABELS}, title="Top 12 cities by mean AQI")
    fig.update_yaxes(categoryorder="total ascending")
    show_plot(style_fig(fig, 480))


def page_estimate():
    st.markdown("## Estimate AQI from pollutant readings")
    st.caption("Task A. Pick a city and date, enter the readings, and the saved estimation model does the rest.")
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        c1, c2 = st.columns(2)
        city = c1.selectbox("City", cities, key="est_city")
        d = c2.date_input("Observation date", value=date.today(), key="est_date")
        init_inputs("est")
        preset_bar("est", "est_city")
        vals = pollutant_inputs("est")
        if st.button("Estimate AQI", type="primary", key="est_go", **STRETCH):
            pred = max(float(est["model"].predict(make_features(est, city, d, vals))[0]), 0.0)  # AQI cannot be negative
            st.session_state["res_est"] = dict(aqi=pred, city=city, d=d)
            st.session_state["last_aqi"] = pred
            st.rerun()
    with right:
        r = st.session_state.get("res_est")
        if r:
            render_result(r["aqi"], "Estimated AQI", f"{r['city']}, {r['d']:%d %b %Y}")
        else:
            render_result(None, "Estimated AQI", "Load a preset or enter readings, then press Estimate")


def page_forecast():
    st.markdown("## Forecast tomorrow's AQI")
    st.caption("Task B. Today's readings plus a few recent AQI values, run through the saved forecasting model.")
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        c1, c2 = st.columns(2)
        city = c1.selectbox("City", cities, key="fc_city")
        d = c2.date_input("Today's date", value=date.today(), key="fc_date")
        init_inputs("fc", with_aqi=True)
        preset_bar("fc", "fc_city", with_aqi=True)
        with glass("fc_aqi"):
            st.markdown("#### Recent AQI")
            st.caption("Daily AQI values, most recent first.")
            c = st.columns(3)
            cur = c[0].number_input("Today", min_value=0.0, step=1.0, key="fc_cur")
            lag1 = c[1].number_input("Yesterday", min_value=0.0, step=1.0, key="fc_lag1")
            lag2 = c[2].number_input("2 days ago", min_value=0.0, step=1.0, key="fc_lag2")
            c = st.columns(2)
            lag7 = c[0].number_input("7 days ago", min_value=0.0, step=1.0, key="fc_lag7")
            roll7 = c[1].number_input("7-day average, including today", min_value=0.0, step=1.0, key="fc_roll7")
        vals = pollutant_inputs("fc")
        if st.button("Forecast next-day AQI", type="primary", key="fc_go", **STRETCH):
            pred = max(float(forecast["model"].predict(make_features(forecast, city, d, vals, cur, lag1, lag2, lag7, roll7))[0]), 0.0)
            st.session_state["res_fc"] = dict(aqi=pred, city=city, d=pd.Timestamp(d) + pd.Timedelta(days=1), cur=cur)
            st.session_state["last_aqi"] = pred
            st.rerun()
    with right:
        r = st.session_state.get("res_fc")
        if r:
            diff = r["aqi"] - r["cur"]
            arrow, word = ("▲", "higher") if diff > 0 else ("▼", "lower")
            chip = f'<div style="text-align:center"><span class="chip">{arrow} {abs(diff):.0f} {word} than today ({r["cur"]:.0f})</span></div>'
            render_result(r["aqi"], "Tomorrow's AQI", f"{r['city']}, {r['d']:%A %d %B %Y}", extra=chip)
            st.caption("A model forecast from the values you entered, not a live reading.")
        else:
            render_result(None, "Tomorrow's AQI", "Load a preset or enter readings, then press Forecast")


def page_category():
    st.markdown("## What does this AQI mean?")
    if clf is None:
        st.caption("Task C. Your notebook does not save its classifier yet, so this uses the official CPCB bands. Drag the slider to see what each level means.")
        left, right = st.columns([1.2, 1], gap="large")
        with left:
            with glass("cat_slider"):
                v = st.slider("AQI", 0, 500, 150)
                st.caption("The gauge goes up to 500. Readings above 400 are all Severe.")
        with right:
            render_result(float(v), "AQI category", "CPCB bands")
        return
    st.caption("Task C. Enter readings and the saved classifier predicts the category.")
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        c1, c2 = st.columns(2)
        city = c1.selectbox("City", cities, key="cl_city")
        d = c2.date_input("Observation date", value=date.today(), key="cl_date")
        init_inputs("cl")
        preset_bar("cl", "cl_city")
        vals = pollutant_inputs("cl")
        if st.button("Classify air quality", type="primary", key="cl_go", **STRETCH):
            x = make_features(clf, city, d, vals)
            label = str(clf["model"].predict(x)[0])
            probs = dict(zip(map(str, clf["model"].classes_), clf["model"].predict_proba(x)[0])) if hasattr(clf["model"], "predict_proba") else None
            st.session_state["res_cl"] = dict(label=label, probs=probs, city=city, d=d)
            st.session_state["last_aqi"] = MIDPOINT.get(label, 150)
            st.rerun()
    with right:
        r = st.session_state.get("res_cl")
        if r and r["label"] in MIDPOINT:
            mid = MIDPOINT[r["label"]]
            render_result(float(mid), "Predicted category", f"{r['city']}, {r['d']:%d %b %Y}", big=r["label"], needle_at=mid)
            if r["probs"]:
                pf = pd.DataFrame({"Category": list(r["probs"]), "Probability": list(r["probs"].values())})
                fig = px.bar(pf, x="Category", y="Probability", color="Category", color_discrete_map=COLORS,
                             category_orders={"Category": LABELS}, title="Classifier confidence")
                fig.update_layout(showlegend=False)
                show_plot(style_fig(fig, 300))
        else:
            render_result(None, "Predicted category", "Load a preset or enter readings, then press Classify")


def page_explore():
    st.markdown("## Explore the history")
    c1, c2 = st.columns(2)
    city = c1.selectbox("City", ["All"] + cities)
    pollutant = c2.selectbox("Measure", ["AQI"] + all_poll)
    view = df.copy()
    if city != "All":
        view = view[view.City == city]
    valid = view.dropna(subset=[pollutant])
    st.metric(f"Mean {pollutant}", f"{valid[pollutant].mean():.2f}" if len(valid) else "—")
    daily = valid.groupby("Date", as_index=False)[pollutant].mean()
    fig = px.line(daily, x="Date", y=pollutant, title=f"{pollutant} over time")
    fig.update_traces(line=dict(color=T["accent"], width=2))
    show_plot(style_fig(fig))
    if pollutant != "AQI" and "AQI" in view:
        sc = view[[pollutant, "AQI"]].dropna()
        if len(sc):
            fig = px.scatter(sc.sample(min(3000, len(sc)), random_state=42), x=pollutant, y="AQI", opacity=.45, title=f"{pollutant} against AQI")
            fig.update_traces(marker=dict(color=T["accent"]))
            show_plot(style_fig(fig))
    st.markdown("### Filtered records")
    st.dataframe(view.sort_values("Date", ascending=False), height=350, **STRETCH)
    st.download_button("Download filtered CSV", view.to_csv(index=False).encode("utf-8"), file_name="aqi_filtered_data.csv", mime="text/csv", **STRETCH)


def page_about():
    st.markdown("## About the models")
    st.info("Tasks A and B load the joblib bundles saved by your notebook. Nothing is trained when the app starts.")
    c1, c2 = st.columns(2)
    for col, name, file, bundle in ((c1, "Task A: Estimation", EST_PATH.name, est), (c2, "Task B: Forecasting", FC_PATH.name, forecast)):
        with col:
            with glass(f"about_{file}"):
                st.markdown(f"#### {name}")
                st.code(file)
                st.write(f"Features expected: {len(bundle['features'])}")
                st.write(f"Model: {type(bundle['model']).__name__}")
    st.markdown("### Notebook test results")
    metrics = pd.DataFrame({"Task": ["A: Estimation", "B: Next-day forecast", "C: Category classification"],
                            "Metric": ["R² / RMSE / MAE", "R² / RMSE / MAE", "Accuracy / Macro F1"],
                            "Result": ["0.915 / 27.96 / 16.81", "0.870 / 34.87 / 18.23", "0.787 / 0.766"]})
    st.dataframe(metrics, hide_index=True, **STRETCH)
    st.caption("These are notebook-reported results, not recalculated by the app.")
    if clf is None:
        st.warning("Task C's classifier is not saved by the notebook's final cell yet. Export it as best_category_model.joblib to switch on the trained classifier page.")


# ------------------------------------------------------------------ app shell
est, forecast, clf, missing = load_models()
df = load_data()
cities = sorted(df["City"].dropna().astype(str).unique().tolist()) if df is not None else []
all_poll = [p for p in POLLUTANTS if df is not None and p in df.columns]
MED = {p: (float(df[p].median()) if df[p].notna().any() else 0.0) for p in all_poll} if df is not None else {}

PAGES = {"Overview": page_overview, "Estimate AQI": page_estimate, "Next-day forecast": page_forecast,
         "Category": page_category, "Explore data": page_explore, "About the models": page_about}

with st.sidebar:
    st.markdown("<div class='side-brand'>AQI Insight</div>", unsafe_allow_html=True)
    st.caption("Air quality intelligence for Indian cities")
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider()
    sky = st.selectbox("Sky", [AUTO] + list(THEMES), format_func=lambda k: k if k == AUTO else f"{THEMES[k]['icon']}  {k}",
                       help="Auto follows your latest result: clear air gets a sunny sky, heavy pollution gets haze.")
    st.divider()
    if df is not None:
        st.caption("Historical dataset: 2015 to 2020")
        st.caption(f"{len(df):,} observations across {len(cities)} cities")

if sky == AUTO:
    last = st.session_state.get("last_aqi")
    theme_name = AIR_THEME[category(last)] if last is not None else SEASON_THEME[date.today().month]
    why = "follows your latest result" if last is not None else "matches the season"
else:
    theme_name, why = sky, "your pick"
T = THEMES[theme_name]
apply_theme(T)

st.markdown(
    f"<div class='hero'><span class='sky-chip'>{T['icon']} {theme_name}, {why}</span>"
    "<h1>AQI Insight</h1><p>See what is in the air today, what tomorrow looks like, and what to do about it.</p></div>",
    unsafe_allow_html=True)

if missing:
    st.error("Original trained model files are missing. Put these files in the same folder as app.py: " + ", ".join(missing))
    st.info("This app loads your notebook's saved joblib bundles. It does not retrain Task A or Task B.")
    st.stop()
if df is None:
    st.error("city_day.csv was not found. Put it in the same folder as app.py.")
    st.stop()

PAGES[page]()