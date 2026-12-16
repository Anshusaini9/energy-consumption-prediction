import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Energy Dashboard", layout="wide")

@st.cache_data
def load_data():
    res = pd.read_csv("data/results.csv", parse_dates=["date"])
    imp = pd.read_csv("data/shap_importance.csv", index_col=0)
    return res, imp

results, imp = load_data()

st.title("Energy Consumption Prediction & Anomaly Detection")
st.caption("UCI Appliances Energy dataset | XGBoost | Test period: 30 Apr - 27 May 2016")

# ---------- Sidebar ----------
st.sidebar.header("Filters")
min_d, max_d = results["date"].min().date(), results["date"].max().date()
dates = st.sidebar.date_input("Date range", (min_d, max_d), min_value=min_d, max_value=max_d)
if len(dates) != 2:
    st.warning("Please select both a start and an end date.")
    st.stop()
start, end = dates

method = st.sidebar.radio(
    "Anomaly method",
    ["Final (hourly + high-side + min size)", "Hourly 3σ", "Global 3σ"],
)
col_map = {
    "Final (hourly + high-side + min size)": "anomaly_final",
    "Hourly 3σ": "anomaly_hourly",
    "Global 3σ": "anomaly",
}
acol = col_map[method]

mask = (results["date"].dt.date >= start) & (results["date"].dt.date <= end)
view = results[mask]

# ---------- Metrics ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("MAE (Wh)", f"{mean_absolute_error(view['actual'], view['pred']):.1f}")
c2.metric("RMSE (Wh)", f"{np.sqrt(mean_squared_error(view['actual'], view['pred'])):.1f}")
c3.metric("R²", f"{r2_score(view['actual'], view['pred']):.3f}")
c4.metric("Anomalies", int(view[acol].sum()))

# ---------- Actual vs Predicted ----------
st.subheader("Actual vs Predicted")
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(view["date"], view["actual"], label="Actual", linewidth=0.8)
ax.plot(view["date"], view["pred"], label="Predicted", linewidth=0.8, alpha=0.8)
a = view[view[acol]]
ax.scatter(a["date"], a["actual"], color="red", s=14, label="Anomaly", zorder=3)
ax.set_ylabel("Energy (Wh)")
ax.legend()
st.pyplot(fig)

# ---------- Hour pattern + SHAP ----------
left, right = st.columns(2)

with left:
    st.subheader("Average consumption by hour")
    hourly = view.groupby(view["date"].dt.hour)["actual"].mean()
    fig2, ax2 = plt.subplots(figsize=(6, 3.5))
    hourly.plot(kind="bar", ax=ax2)
    ax2.set_xlabel("Hour of day")
    ax2.set_ylabel("Avg Wh")
    st.pyplot(fig2)

with right:
    st.subheader("Feature importance (SHAP)")
    fig3, ax3 = plt.subplots(figsize=(6, 3.5))
    imp["mean_abs_shap"].plot(kind="barh", ax=ax3)
    ax3.set_xlabel("Mean |SHAP value|")
    st.pyplot(fig3)

# ---------- Anomaly table ----------
st.subheader("Flagged anomalies")
st.dataframe(
    a[["date", "actual", "pred", "error"]]
    .round({"actual": 1, "pred": 1, "error": 1})
    .sort_values("error", ascending=False),
    width="stretch",
)

st.info(
    "Note: anomalies are model-surprise spikes (prediction error above a threshold), "
    "not confirmed faults. The model uses recent history (lag_1 dominates), so it "
    "tends to underpredict spikes and detect them late."
)