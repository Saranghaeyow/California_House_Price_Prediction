import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="California House Price Predictor", page_icon="🏠", layout="wide")

st.title("🏠 California House Price Predictor")
st.markdown("Predict house prices using the **California Housing Dataset** and **Linear Regression**.")

@st.cache_resource
def train_model():
    housing = fetch_california_housing()
    X, y = housing.data, housing.target
    feature_names = housing.feature_names

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    return model, scaler, feature_names, rmse, r2, X, y

model, scaler, feature_names, rmse, r2, X, y = train_model()

# --- Model Metrics ---
st.subheader("📊 Model Performance")
col1, col2, col3, col4 = st.columns(4)
col1.metric("R² Score",        f"{r2:.4f}",             help="1.0 = perfect prediction")
col2.metric("RMSE",            f"${rmse * 100000:,.0f}", help="Average prediction error")
col3.metric("Training Samples", "16,512")
col4.metric("Test Samples",     "4,128")

st.divider()

# --- Sidebar Inputs ---
st.sidebar.header("🔧 Input House Features")
st.sidebar.markdown("Adjust the sliders to describe a house:")

med_inc  = st.sidebar.slider("Median Income (×$10K)",     0.5,  15.0, 8.33,  0.1,  help="Neighborhood median income")
house_age = st.sidebar.slider("House Age (years)",          1,    52,   28,    1,    help="Median age of houses in block")
ave_rooms = st.sidebar.slider("Avg Rooms per House",        1.0,  15.0, 5.43,  0.1,  help="Average number of rooms")
ave_bedrms= st.sidebar.slider("Avg Bedrooms per House",     0.5,  5.0,  1.10,  0.1,  help="Average number of bedrooms")
population= st.sidebar.slider("Block Population",           3,    5000, 1425,  10,   help="Total people in census block")
ave_occup = st.sidebar.slider("Avg Occupancy",              1.0,  10.0, 2.82,  0.1,  help="Average people per household")
latitude  = st.sidebar.slider("Latitude",                   32.5, 42.0, 35.63, 0.01, help="How far north (higher = more north)")
longitude = st.sidebar.slider("Longitude",                 -124.5,-114.3,-119.57,0.01,help="How far west (more negative = more west)")

# --- Prediction ---
input_data = np.array([[med_inc, house_age, ave_rooms, ave_bedrms, population, ave_occup, latitude, longitude]])
input_scaled = scaler.transform(input_data)
prediction = model.predict(input_scaled)[0]
price = max(0, prediction) * 100_000

st.subheader("🎯 Prediction Result")
pcol1, pcol2, pcol3 = st.columns(3)
pcol1.metric("Estimated Price",  f"${price:,.0f}")
pcol2.metric("Price Range (low)",f"${price * 0.85:,.0f}", delta="-15% margin")
pcol3.metric("Price Range (high)",f"${price * 1.15:,.0f}", delta="+15% margin")

# Income tier
if med_inc > 7:
    tier, color = "Premium Area", "🟢"
elif med_inc > 4:
    tier, color = "Average Area", "🟡"
else:
    tier, color = "Below Average Area", "🔴"
st.info(f"{color} **Income Tier:** {tier}  |  **Location:** {latitude:.2f}°N, {abs(longitude):.2f}°W")

st.divider()

# --- Feature Importance ---
st.subheader("📈 Feature Importance")
st.markdown("How much each feature influences the prediction (based on model weights × scaled input):")

contributions = {}
scaled_vals = input_scaled[0]
for i, name in enumerate(feature_names):
    contributions[name] = model.coef_[i] * scaled_vals[i]

contrib_df = pd.DataFrame({
    "Feature":      list(contributions.keys()),
    "Contribution": list(contributions.values()),
    "Direction":    ["↑ Increases price" if v >= 0 else "↓ Decreases price" for v in contributions.values()]
}).sort_values("Contribution", key=abs, ascending=False)

for _, row in contrib_df.iterrows():
    color = "normal" if row["Contribution"] >= 0 else "inverse"
    st.progress(
        min(abs(row["Contribution"]) / contrib_df["Contribution"].abs().max(), 1.0),
        text=f"**{row['Feature']}** — {row['Direction']} ({row['Contribution']:.4f})"
    )

st.divider()

# --- Dataset Overview ---
with st.expander("📂 View Raw Dataset (first 10 rows)"):
    housing = fetch_california_housing(as_frame=True)
    st.dataframe(housing.frame.head(10), use_container_width=True)
    st.caption(f"Full dataset: {len(housing.frame):,} rows × {len(housing.frame.columns)} columns")

# --- About ---
with st.expander("ℹ️ About this app"):
    st.markdown("""
    **Dataset:** California Housing Dataset (1990 U.S. Census)  
    **Model:** Linear Regression (scikit-learn)  
    **Features:** 8 neighborhood-level features  
    **Target:** Median house value (in $100,000s)  

    Each row in the dataset represents a **census block group** — a small geographic area 
    with roughly 600–3,000 residents. The model learned patterns from 16,512 training samples 
    and is evaluated on 4,128 test samples.
    """)