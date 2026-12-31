import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))  # lets the saved model find src/features.py

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Used Car Price Estimator", page_icon="🚘", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;600&family=Barlow+Condensed:wght@600;700&display=swap');
.stApp p, .stApp label, .stApp input {font-family: 'Barlow', sans-serif;}
.stApp h1, .stApp h3 {font-family: 'Barlow Condensed', sans-serif; letter-spacing: .01em;}
.plate {background:#F6C445; color:#14202B; border:3px solid #14202B; outline:3px solid #F6C445;
        border-radius:10px; padding:18px 24px; margin:6px 3px 14px; text-align:center;}
.plate b {display:block; font:700 clamp(2.4rem,6vw,4rem)/1.1 'Barlow Condensed',sans-serif;}
.plate span {font:600 1rem 'Barlow',sans-serif;}
.stApp {background:radial-gradient(1000px 500px at 80% -10%, #2B4A66 0%, #14202B 60%);}
header[data-testid="stHeader"] {background:transparent;}
.hero {background:linear-gradient(120deg,#1F3A52,#16283A); border:1px solid #35536E;
       border-radius:22px; padding:26px 30px 0; overflow:hidden; margin-bottom:18px;}
.hero h1 {margin:0; padding:0; font-size:clamp(2.2rem,5vw,3.4rem); color:#fff;}
.hero p {color:#B9CBDA; margin:4px 0 14px;}
.road {height:46px; margin:0 -30px; background:#0D161F; position:relative;}
.road:before {content:""; position:absolute; top:21px; left:0; right:0; height:4px;
       background:repeating-linear-gradient(90deg,#F6C445 0 34px,transparent 34px 64px);
       animation:drive 1s linear infinite;}
.car {position:absolute; bottom:8px; left:12%; font-size:2rem; transform:scaleX(-1);}
@keyframes drive {to {background-position:-64px 0;}}
@media (prefers-reduced-motion: reduce) {.road:before {animation:none;}}
.plate {box-shadow:0 14px 40px rgba(246,196,69,.28);}
.gauge {margin:8px 0 22px;}
.bar {position:relative; height:14px; border-radius:8px;
      background:linear-gradient(90deg,#4FB286,#F6C445,#E8735A);}
.pin {position:absolute; top:-5px; width:6px; height:24px; border-radius:3px;
      background:#fff; transform:translateX(-50%);}
.ends {display:flex; justify-content:space-between; gap:12px; margin-top:8px; color:#B9CBDA;}
[data-testid="stMetric"] {background:#1D2D3C; border:1px solid #35536E;
      border-left:5px solid #F6C445; border-radius:14px; padding:14px 18px;}
[data-testid="stSidebar"] {border-right:3px solid #F6C445;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#22405C 0%,#16283A 45%,#0D161F 100%);}
.side {background:#F6C445; color:#14202B; border-radius:16px; padding:14px 16px; margin-bottom:6px;
       font:700 1.7rem/1.2 'Barlow Condensed',sans-serif;}
.side small {display:block; font:600 .9rem 'Barlow',sans-serif;}
[data-testid="stSidebar"] h3 {border-bottom:2px dashed #F6C445; padding-bottom:6px;}
[data-testid="stSidebar"] [data-baseweb="select"] > div {background:#0F1C29;
       border:1px solid #4A6B88; border-radius:12px;}
[data-testid="stSidebar"] [data-baseweb="select"] > div:hover {border-color:#F6C445;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "model.pkl")


@st.cache_data
def load_data():
    data = pd.read_csv(ROOT / "data" / "processed" / "used_cars_clean.csv")
    data["model"] = data["model"].str.replace("Maruti Suzuki", "Maruti")
    return data


def inr(x):
    return f"₹{x / 1e7:.2f} crore" if x >= 1e7 else f"₹{x / 1e5:.2f} lakh"


saved, data = load_model(), load_data()
opts = saved["options"]


def choose(label, series):
    return st.sidebar.selectbox(label, sorted(series.unique()))


st.sidebar.markdown('<div class="side">🚘 Your car<small>Change any detail to update the price</small></div>',
                    unsafe_allow_html=True)
st.sidebar.subheader("🏷️ Make and model")
brand = choose("Brand", opts["brand"])
by_brand = opts[opts["brand"] == brand]
model = choose("Model", by_brand["model"])
rows = by_brand[by_brand["model"] == model]
st.sidebar.subheader("⚙️ Specifications")
fuel = choose("Fuel type", rows["fuel_type"])
gearbox = choose("Transmission", rows["transmission_type"])
body = choose("Body type", rows["bodytype"])
city = choose("City", opts["city"])
st.sidebar.subheader("🛣️ Usage")
year = st.sidebar.slider("Manufacturing year", 2000, 2025, 2020)
km = st.sidebar.slider("Kilometres driven", 1000, 300000, 40000, step=1000)
owners = st.sidebar.segmented_control("Number of owners", [1, 2, 3, 4, 5, 6], default=1) or 1

car = {"brand": brand, "model": model, "fuel_type": fuel,
       "transmission_type": gearbox, "bodytype": body, "city": city,
       "car_age": 2026 - year, "km_driven": km, "number_of_owners": owners}
price = float(np.exp(saved["model"].predict(pd.DataFrame([car])))[0])
err = saved["error_80"]

similar = data[(data["model"] == model)
               & (data["fuel_type"] == fuel)
               & (data["transmission_type"] == gearbox)
               & data["manufacturing_year"].between(year - 1, year + 1)]

st.markdown(
    '<div class="hero"><h1>Used Car Price Estimator</h1>'
    '<p>Learning demo based on listed prices, not actual sale prices.</p>'
    '<div class="road"><div class="car">🚗</div></div></div>',
    unsafe_allow_html=True)

low, high = price * max(1 - err, 0), price * (1 + err)
pin = (price - low) / (high - low) * 100
st.markdown(
    f'<div class="plate"><span>Estimated listing price for your {model}</span>'
    f'<b>{inr(price)}</b></div>'
    f'<div class="gauge"><div class="bar"><div class="pin" style="left:{pin:.0f}%"></div></div>'
    f'<div class="ends"><span>Low {inr(low)}</span><span>Likely range</span>'
    f'<span>High {inr(high)}</span></div></div>',
    unsafe_allow_html=True)

if len(rows) < 5:
    st.warning("Very few listings for this model, so treat this with caution.")
if price < 300_000 or price > 2_500_000:
    st.warning("The model is less accurate in this price range.")

compare, age_tab, about = st.tabs(["Similar cars", "Price by year", "About the model"])

with compare:
    if len(similar) < 5:
        st.info("Too few similar cars to check this estimate. Check current listings.")
    else:
        middle = similar["price"].median()
        gap = (price - middle) / middle
        a, b, c = st.columns(3)
        a.metric("Similar cars", len(similar))
        b.metric("Their median price", inr(middle))
        c.metric("Their median distance", f"{similar['km_driven'].median():,.0f} km")
        if abs(gap) > 0.15:
            st.warning(f"The estimate is {abs(gap):.0%} {'above' if gap > 0 else 'below'} "
                       "similar listings. Check current listings before using it.")
        st.scatter_chart(similar, x="km_driven", y="price",
                         x_label="Kilometres driven", y_label="Listed price (₹)",
                         color="#F6C445")
        with st.expander("See these listings"):
            st.dataframe(similar[["manufacturing_year", "km_driven", "city", "price"]]
                         .sort_values("km_driven"), hide_index=True)

with age_tab:
    years = list(range(max(2000, year - 5), min(2025, year + 5) + 1))
    curve = pd.DataFrame([{**car, "car_age": 2026 - y} for y in years])
    trend = pd.DataFrame({"Year": [str(y) for y in years],
                          "Estimate": np.exp(saved["model"].predict(curve))})
    st.line_chart(trend, x="Year", y="Estimate",
                  y_label="Estimated price (₹)", color="#F6C445")
    st.caption("The same car with a different manufacturing year. "
               "Kilometres and other details stay as you set them.")

with about:
    st.write("Ridge regression on log price, with a separate age effect for each car model.")
    a, b, c = st.columns(3)
    a.metric("R² (log price)", "0.940")
    b.metric("Average error", "₹1.22 lakh")
    c.metric("Median error", "10.6%")
    st.caption("Scores are from a random test split of the same dataset. "
               "They do not show accuracy on today's market.")