import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import date
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="AQI Insight | Air Quality Intelligence", page_icon="🌫️", layout="wide")
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "city_day.csv"
EST_PATH = ROOT / "best_estimation_model.joblib"
FC_PATH = ROOT / "best_forecast_model.joblib"
CLF_PATH = ROOT / "best_category_model.joblib"  # optional; notebook currently does not save this model
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
BINS = [-0.01, 50, 100, 200, 300, 400, np.inf]
LABELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
SEASON_MAP = {12:"Winter",1:"Winter",2:"Winter",3:"Summer",4:"Summer",5:"Summer",6:"Monsoon",7:"Monsoon",8:"Monsoon",9:"Monsoon",10:"PostMonsoon",11:"PostMonsoon"}

st.markdown("""<style>
.block-container{padding-top:1.6rem;padding-bottom:2rem;max-width:1450px}
.hero{padding:1.5rem 1.7rem;border-radius:18px;background:linear-gradient(115deg,#10243a,#1c4960);color:white;margin-bottom:1.2rem}
.hero h1{font-size:2.2rem;margin:0 0 .35rem 0}.hero p{color:#c6d9e5;margin:0}
.metric-card{padding:1rem 1.1rem;border:1px solid rgba(128,128,128,.25);border-radius:14px}
.small-muted{color: #8b98a7;font-size:.88rem}
div[data-testid="stMetric"]{background:rgba(128,128,128,.07);padding:14px;border-radius:12px}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    missing=[p.name for p in [EST_PATH,FC_PATH] if not p.exists()]
    if missing: return None, None, None, missing
    a=joblib.load(EST_PATH); b=joblib.load(FC_PATH)
    c=joblib.load(CLF_PATH) if CLF_PATH.exists() else None
    return a,b,c,[]

@st.cache_data
def load_data():
    if not DATA_PATH.exists(): return None
    df=pd.read_csv(DATA_PATH)
    df["Date"]=pd.to_datetime(df["Date"], errors="coerce")
    return df

def category(v):
    return str(pd.cut([float(v)], bins=BINS, labels=LABELS)[0])

def make_features(bundle, city, d, pollutant_values, current_aqi=None, lag1=None, lag2=None, lag7=None, roll7=None):
    """Build a single row in exactly the saved bundle's feature order."""
    features=list(bundle["features"])
    month=d.month
    vals={p:float(pollutant_values.get(p,0.0)) for p in POLLUTANTS}
    vals.update({"Month_sin":np.sin(2*np.pi*month/12),"Month_cos":np.cos(2*np.pi*month/12),"DayOfWeek":d.weekday()})
    season=SEASON_MAP[month]
    vals.update({f"Season_{s}":int(season==s) for s in ["Winter","Summer","Monsoon","PostMonsoon"]})
    # City dummy columns are stored in the bundle's feature list (City_<name>).
    for f in features:
        if f.startswith("City_"):
            vals[f]=int(f==f"City_{city}")
    if current_aqi is not None:
        vals.update({"AQI":float(current_aqi),"AQI_lag1":float(lag1),"AQI_lag2":float(lag2),"AQI_lag7":float(lag7),"AQI_roll7":float(roll7)})
    row=pd.DataFrame([{f:vals.get(f,0.0) for f in features}], columns=features)
    return row

def show_category(value):
    c=category(value)
    colors={"Good":"#16865b","Satisfactory":"#69a843","Moderate":"#c59a22","Poor":"#d97732","Very Poor":"#c94c4c","Severe":"#8e2c43"}
    st.markdown(f"<div style='padding:12px 16px;border-radius:12px;background:{colors[c]};color:white;font-weight:700;font-size:1.1rem'>AQI {float(value):.1f} · {c}</div>",unsafe_allow_html=True)

st.markdown("<div class='hero'><h1>AQI Insight</h1><p>Air Quality Intelligence · Estimation, next-day forecasting and category analysis for Indian cities</p></div>",unsafe_allow_html=True)

est,forecast,clf,missing=load_models()
df=load_data()
if missing:
    st.error("Original trained model files are missing. Put these files in the same folder as app.py: " + ", ".join(missing))
    st.info("This app loads your notebook's saved joblib bundles. It does not retrain Task A or Task B.")
    st.stop()
if df is None:
    st.error("city_day.csv was not found. Put it in the same folder as app.py.")
    st.stop()

cities=sorted(df["City"].dropna().astype(str).unique().tolist())
all_poll=[p for p in POLLUTANTS if p in df.columns]
with st.sidebar:
    st.title("AQI Insight")
    page=st.radio("Navigate",["Overview","AQI Estimation","Next-Day Forecast","Category Classification","Explore Data","About Models"])
    st.divider()
    st.caption("Historical dataset: 2015–2020")
    st.caption(f"{len(df):,} observations · {len(cities)} cities")

if page=="Overview":
    st.subheader("India air quality at a glance")
    valid=df.dropna(subset=["AQI"])
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Records",f"{len(df):,}")
    c2.metric("Cities",len(cities))
    c3.metric("Average AQI",f"{valid.AQI.mean():.1f}")
    c4.metric("Median AQI",f"{valid.AQI.median():.1f}")
    st.markdown("### AQI trend over time")
    city=st.selectbox("Choose city",["All cities"]+cities,key="overview_city")
    view=valid if city=="All cities" else valid[valid.City==city]
    trend=view.groupby("Date",as_index=False).AQI.mean()
    fig=px.line(trend,x="Date",y="AQI",title=f"Daily average AQI · {city}")
    fig.update_layout(height=420, yaxis_title="AQI", xaxis_title="Date")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("### Highest average AQI by city")
    ranking=valid.groupby("City",as_index=False).AQI.mean().sort_values("AQI",ascending=False).head(12)
    st.plotly_chart(px.bar(ranking,x="AQI",y="City",orientation="h",title="Top 12 cities by mean AQI",color="AQI",color_continuous_scale="OrRd"),use_container_width=True)

elif page=="AQI Estimation":
    st.subheader("Task A · Estimate AQI from pollutant concentrations")
    st.write("Enter pollutant concentrations and a city/date. The original saved estimation model will be used.")
    with st.form("estimate_form"):
        col1,col2=st.columns(2)
        city=col1.selectbox("City",cities)
        d=col2.date_input("Observation date",value=date.today())
        st.markdown("#### Pollutant concentrations")
        defaults={p:float(df[p].median()) if p in df and df[p].notna().any() else 0.0 for p in all_poll}
        pollutant_values={}
        cols=st.columns(3)
        for i,p in enumerate(all_poll):
            pollutant_values[p]=cols[i%3].number_input(p,value=max(0.0,defaults[p]),min_value=0.0,step=0.1,format="%.2f")
        submitted=st.form_submit_button("Estimate AQI",type="primary",use_container_width=True)
    if submitted:
        x=make_features(est,city,d,pollutant_values)
        pred=float(est["model"].predict(x)[0])
        st.markdown("### Estimated air quality")
        a,b=st.columns([1,2]); a.metric("Predicted AQI",f"{pred:.1f}"); b.markdown("**CPCB-style category (derived from predicted AQI)**"); show_category(pred)
        st.caption("The category shown here is calculated from the predicted AQI using the notebook's CPCB bins; it is not a separate classifier prediction.")

elif page=="Next-Day Forecast":
    st.subheader("Task B · Forecast tomorrow's AQI")
    st.write("Provide today's pollutant readings and recent AQI history. The original saved forecasting model will be used.")
    with st.form("forecast_form"):
        a,b=st.columns(2)
        city=a.selectbox("City",cities,key="forecast_city")
        d=b.date_input("Today's date",value=date.today(),key="forecast_date")
        c1,c2,c3=st.columns(3)
        current=c1.number_input("Today's AQI",min_value=0.0,value=150.0,step=1.0)
        lag1=c2.number_input("AQI yesterday (lag 1)",min_value=0.0,value=145.0,step=1.0)
        lag2=c3.number_input("AQI 2 days ago (lag 2)",min_value=0.0,value=140.0,step=1.0)
        c4,c5=st.columns(2)
        lag7=c4.number_input("AQI 7 days ago (lag 7)",min_value=0.0,value=155.0,step=1.0)
        roll7=c5.number_input("7-day rolling average (including today)",min_value=0.0,value=150.0,step=1.0)
        st.markdown("#### Today's pollutant concentrations")
        defaults={p:float(df[p].median()) if p in df and df[p].notna().any() else 0.0 for p in all_poll}
        pollutant_values={}; cols=st.columns(3)
        for i,p in enumerate(all_poll): pollutant_values[p]=cols[i%3].number_input(p,value=max(0.0,defaults[p]),min_value=0.0,step=0.1,format="%.2f",key=f"fc_{p}")
        submitted=st.form_submit_button("Forecast next-day AQI",type="primary",use_container_width=True)
    if submitted:
        x=make_features(forecast,city,d,pollutant_values,current,lag1,lag2,lag7,roll7)
        pred=float(forecast["model"].predict(x)[0])
        tomorrow=pd.Timestamp(d)+pd.Timedelta(days=1)
        st.markdown(f"### Forecast for {tomorrow.strftime('%d %B %Y')}")
        st.metric("Predicted next-day AQI",f"{pred:.1f}")
        show_category(pred)
        st.caption("This is a model forecast based on manually supplied current and historical values, not a live AQI reading.")

elif page=="Category Classification":
    st.subheader("Task C · AQI category")
    if clf is None:
        st.warning("Your notebook trains Task C but does not currently save its classifier. This page can still convert a numeric AQI to its CPCB category, but that is a rule-based mapping, not a machine-learning classification.")
        value=st.number_input("Enter AQI",min_value=0.0,max_value=3000.0,value=150.0,step=1.0)
        if st.button("Show category",type="primary"):
            show_category(value)
    else:
        st.write("The saved Task C classifier is available. Enter pollutant concentrations to classify the category using that trained model.")
        with st.form("classify_form"):
            c1,c2=st.columns(2)
            city=c1.selectbox("City",cities,key="class_city")
            d=c2.date_input("Observation date",value=date.today(),key="class_date")
            defaults={p:float(df[p].median()) if p in df and df[p].notna().any() else 0.0 for p in all_poll}
            pollutant_values={}; cols=st.columns(3)
            for i,p in enumerate(all_poll): pollutant_values[p]=cols[i%3].number_input(p,value=max(0.0,defaults[p]),min_value=0.0,step=0.1,format="%.2f",key=f"cl_{p}")
            submitted=st.form_submit_button("Classify air quality",type="primary",use_container_width=True)
        if submitted:
            x=make_features(clf,city,d,pollutant_values)
            predicted=str(clf["model"].predict(x)[0])
            st.markdown("### Predicted AQI category")
            st.success(predicted)
            if hasattr(clf["model"],"predict_proba"):
                probs=clf["model"].predict_proba(x)[0]
                st.plotly_chart(px.bar(x=list(clf["model"].classes_),y=probs,labels={"x":"Category","y":"Probability"},title="Classifier confidence by category"),use_container_width=True)

elif page=="Explore Data":
    st.subheader("Explore historical air quality")
    c1,c2=st.columns(2)
    city=c1.selectbox("City",["All"]+cities)
    pollutant=c2.selectbox("Measure",["AQI"]+all_poll)
    view=df.copy()
    if city!="All": view=view[view.City==city]
    valid=view.dropna(subset=[pollutant])
    st.metric(f"Mean {pollutant}",f"{valid[pollutant].mean():.2f}" if len(valid) else "—")
    daily=valid.groupby("Date",as_index=False)[pollutant].mean()
    st.plotly_chart(px.line(daily,x="Date",y=pollutant,title=f"{pollutant} over time"),use_container_width=True)
    if pollutant!="AQI" and "AQI" in view:
        scatter=view[[pollutant,"AQI"]].dropna()
        st.plotly_chart(px.scatter(scatter.sample(min(3000,len(scatter)),random_state=42),x=pollutant,y="AQI",opacity=.45,title=f"{pollutant} vs AQI"),use_container_width=True)
    st.markdown("#### Filtered records")
    st.dataframe(view.sort_values("Date",ascending=False),use_container_width=True,height=350)
    st.download_button("Download filtered CSV",view.to_csv(index=False).encode("utf-8"),file_name="aqi_filtered_data.csv",mime="text/csv")

elif page=="About Models":
    st.subheader("Model artifacts and notebook results")
    st.success("Task A and Task B load the original joblib bundles created by your notebook. No model training happens when this app starts.")
    c1,c2=st.columns(2)
    with c1:
        st.markdown("**Task A · Estimation**")
        st.code("best_estimation_model.joblib")
        st.write(f"Features expected: {len(est['features'])}")
        st.write(f"Model: {type(est['model']).__name__}")
    with c2:
        st.markdown("**Task B · Forecasting**")
        st.code("best_forecast_model.joblib")
        st.write(f"Features expected: {len(forecast['features'])}")
        st.write(f"Model: {type(forecast['model']).__name__}")
    st.markdown("**Notebook test metrics (as previously recorded)**")
    metrics=pd.DataFrame({"Task":["A · Estimation","B · Next-day forecast","C · Category classification"],"Metric":["R² / RMSE / MAE","R² / RMSE / MAE","Accuracy / Macro F1"],"Result":["0.915 / 27.96 / 16.81","0.870 / 34.87 / 18.23","0.787 / 0.766"]})
    st.dataframe(metrics,hide_index=True,use_container_width=True)
    st.caption("These are notebook-reported evaluation results, not recalculated by the frontend.")
    st.warning("Task C's classifier is not saved by the current notebook final cell. See README for the one-line addition needed to export it.")
