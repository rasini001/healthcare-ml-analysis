import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Patient Health Outcomes Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f172a, #111827, #1e293b);
        color: #f8fafc;
    }

    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        font-size: 1.05rem;
        color: #cbd5e1;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-top: 1.2rem;
        margin-bottom: 0.7rem;
    }

    .kpi-card {
        background: linear-gradient(135deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
        padding: 1rem;
        border-radius: 18px;
        border: 1px solid rgba(148,163,184,0.25);
        box-shadow: 0 8px 24px rgba(0,0,0,0.25);
    }

    .kpi-label {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin-bottom: 0.35rem;
    }

    .kpi-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #38bdf8;
    }

    .insight-box {
        background: rgba(15, 23, 42, 0.85);
        border-left: 5px solid #22c55e;
        padding: 1rem;
        border-radius: 12px;
        color: #e2e8f0;
        margin-top: 0.8rem;
        margin-bottom: 0.8rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(148,163,184,0.25);
        padding: 10px;
        border-radius: 14px;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111827, #0f172a);
    }
</style>
""", unsafe_allow_html=True)

DATA_PATH = "data/processed/board_month_panel_model.csv"

TARGET = "ae_pct_within4"
FEATURES = [
    "ae_attendances",
    "beds_occupancy_pct",
    "delayed_beddays_scotland"
]

LABELS = {
    "hb_code": "NHS Board",
    "month": "Month",
    "ae_attendances": "A&E Patient Visits",
    "ae_within4": "Patients Seen Within 4 Hours",
    "ae_pct_within4": "A&E Performance (% within 4 hours)",
    "beds_occupancy_pct": "Hospital Bed Occupancy (%)",
    "delayed_beddays_scotland": "Delayed Hospital Discharges"
}

PLOT_TEMPLATE = "plotly_dark"

@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None

    df = pd.read_csv(DATA_PATH)

    if "month" in df.columns:
        df["month"] = pd.PeriodIndex(df["month"], freq="M").to_timestamp()

    return df


@st.cache_resource
def train_model(df):
    model_df = df[FEATURES + [TARGET]].copy()

    for col in FEATURES + [TARGET]:
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce")

    model_df = model_df.replace([np.inf, -np.inf], np.nan).dropna()

    X = model_df[FEATURES]
    y = model_df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred)
    }

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    pred_df = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })

    return model, metrics, importance_df, pred_df


def human_columns(df):
    renamed = df.copy()
    renamed.columns = [LABELS.get(c, c) for c in renamed.columns]
    return renamed


def kpi_card(label, value):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown('<div class="main-title">Patient Health Outcomes Prediction Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Machine learning analysis of A&amp;E performance and healthcare system pressure in NHS Scotland</div>',
    unsafe_allow_html=True
)

df = load_data()

if df is None:
    st.error("Processed dataset not found. Please generate data/processed/board_month_panel_model.csv first.")
    st.stop()

required_cols = ["hb_code", "month", TARGET] + FEATURES
missing_cols = [c for c in required_cols if c not in df.columns]

if missing_cols:
    st.error(f"Missing required columns in dataset: {missing_cols}")
    st.stop()

st.sidebar.title("Dashboard Filters")

boards = sorted(df["hb_code"].dropna().unique().tolist())
selected_boards = st.sidebar.multiselect(
    "Select NHS Boards",
    options=boards,
    default=boards
)

min_date = df["month"].min()
max_date = df["month"].max()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date.date(), max_date.date()),
    min_value=min_date.date(),
    max_value=max_date.date()
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_date, end_date = min_date, max_date

filtered_df = df[
    (df["hb_code"].isin(selected_boards)) &
    (df["month"] >= start_date) &
    (df["month"] <= end_date)
].copy()

if filtered_df.empty:
    st.warning("No data available for the selected filters.")
    st.stop()

model, metrics, importance_df, pred_df = train_model(filtered_df)

st.markdown('<div class="section-title">Overview</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Total Records", f"{len(filtered_df):,}")
with c2:
    kpi_card("Average A&E Performance", f"{filtered_df[TARGET].mean():.2f}%")
with c3:
    kpi_card("Average Bed Occupancy", f"{filtered_df['beds_occupancy_pct'].mean():.2f}%")
with c4:
    kpi_card("Average A&E Patient Visits", f"{filtered_df['ae_attendances'].mean():,.0f}")

st.markdown(
    """
    <div class="insight-box">
    This dashboard predicts <b>A&amp;E Performance</b> using healthcare pressure indicators such as
    patient visits, hospital bed occupancy, and delayed hospital discharges.
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="section-title">Monthly Trends</div>', unsafe_allow_html=True)

trend_df = filtered_df.groupby("month", as_index=False).agg(
    ae_performance=(TARGET, "mean"),
    ae_visits=("ae_attendances", "sum"),
    bed_occupancy=("beds_occupancy_pct", "mean"),
    delayed_discharges=("delayed_beddays_scotland", "mean")
)

tab1, tab2, tab3, tab4 = st.tabs([
    "A&E Performance",
    "A&E Patient Visits",
    "Bed Occupancy",
    "Delayed Discharges"
])

with tab1:
    fig = px.line(
        trend_df,
        x="month",
        y="ae_performance",
        template=PLOT_TEMPLATE,
        title="A&E Performance Over Time",
        markers=True
    )
    fig.update_traces(line=dict(color="#38bdf8", width=3))
    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="A&E Performance (%)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)"
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig = px.line(
        trend_df,
        x="month",
        y="ae_visits",
        template=PLOT_TEMPLATE,
        title="A&E Patient Visits Over Time",
        markers=True
    )
    fig.update_traces(line=dict(color="#f59e0b", width=3))
    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Number of Visits",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)"
    )
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    fig = px.line(
        trend_df,
        x="month",
        y="bed_occupancy",
        template=PLOT_TEMPLATE,
        title="Hospital Bed Occupancy Over Time",
        markers=True
    )
    fig.update_traces(line=dict(color="#ef4444", width=3))
    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Bed Occupancy (%)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)"
    )
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    fig = px.line(
        trend_df,
        x="month",
        y="delayed_discharges",
        template=PLOT_TEMPLATE,
        title="Delayed Hospital Discharges Over Time",
        markers=True
    )
    fig.update_traces(line=dict(color="#22c55e", width=3))
    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Delayed Discharges",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)"
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown('<div class="section-title">NHS Board Comparison</div>', unsafe_allow_html=True)

board_df = filtered_df.groupby("hb_code", as_index=False).agg(
    ae_performance=(TARGET, "mean"),
    ae_visits=("ae_attendances", "sum"),
    bed_occupancy=("beds_occupancy_pct", "mean")
).sort_values("ae_performance", ascending=False)

fig = px.bar(
    board_df,
    x="hb_code",
    y="ae_performance",
    color="ae_performance",
    color_continuous_scale=["#0ea5e9", "#22c55e", "#eab308", "#ef4444"],
    template=PLOT_TEMPLATE,
    title="Average A&E Performance by NHS Board"
)
fig.update_layout(
    xaxis_title="NHS Board",
    yaxis_title="A&E Performance (%)",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,23,42,0.8)"
)
st.plotly_chart(fig, use_container_width=True)

st.markdown('<div class="section-title">Machine Learning Performance</div>', unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)
m1.metric("Mean Absolute Error", f"{metrics['MAE']:.3f}")
m2.metric("Root Mean Squared Error", f"{metrics['RMSE']:.3f}")
m3.metric("R² Score", f"{metrics['R2']:.3f}")

st.markdown('<div class="section-title">Actual vs Predicted A&E Performance</div>', unsafe_allow_html=True)

fig = px.scatter(
    pred_df,
    x="Actual",
    y="Predicted",
    template=PLOT_TEMPLATE,
    title="Actual vs Predicted Values",
    color_discrete_sequence=["#38bdf8"]
)

min_val = min(pred_df["Actual"].min(), pred_df["Predicted"].min())
max_val = max(pred_df["Actual"].max(), pred_df["Predicted"].max())

fig.add_trace(
    go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode="lines",
        name="Ideal Prediction Line",
        line=dict(color="#f43f5e", dash="dash", width=2)
    )
)

fig.update_layout(
    xaxis_title="Actual A&E Performance (%)",
    yaxis_title="Predicted A&E Performance (%)",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,23,42,0.8)"
)
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)

with left:
    st.markdown('<div class="section-title">Key Drivers of A&E Performance</div>', unsafe_allow_html=True)

    imp = importance_df.copy()
    imp["Feature Label"] = imp["Feature"].map(LABELS)

    fig = px.bar(
        imp,
        x="Importance",
        y="Feature Label",
        orientation="h",
        template=PLOT_TEMPLATE,
        color="Importance",
        color_continuous_scale=["#22c55e", "#38bdf8", "#a855f7"],
        title="Feature Importance"
    )
    fig.update_layout(
        xaxis_title="Importance",
        yaxis_title="Feature",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)"
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.markdown('<div class="section-title">Correlation Analysis</div>', unsafe_allow_html=True)

    corr_cols = FEATURES + [TARGET]
    corr_df = filtered_df[corr_cols].corr()

    rename_map = {c: LABELS.get(c, c) for c in corr_cols}
    corr_df = corr_df.rename(index=rename_map, columns=rename_map)

    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        template=PLOT_TEMPLATE,
        title="Correlation Heatmap",
        aspect="auto"
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)"
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown('<div class="section-title">Try a Prediction</div>', unsafe_allow_html=True)

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        input_visits = st.number_input(
            "A&E Patient Visits",
            min_value=0.0,
            value=float(filtered_df["ae_attendances"].median())
        )

    with c2:
        input_beds = st.number_input(
            "Hospital Bed Occupancy (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(round(filtered_df["beds_occupancy_pct"].median(), 2))
        )

    with c3:
        input_delay = st.number_input(
            "Delayed Hospital Discharges",
            min_value=0.0,
            value=float(filtered_df["delayed_beddays_scotland"].median())
        )

    submitted = st.form_submit_button("Predict A&E Performance")

if submitted:
    input_df = pd.DataFrame([{
        "ae_attendances": input_visits,
        "beds_occupancy_pct": input_beds,
        "delayed_beddays_scotland": input_delay
    }])

    predicted_value = model.predict(input_df)[0]

    st.success(f"Predicted A&E Performance: {predicted_value:.2f}% within 4 hours")

st.markdown('<div class="section-title">Filtered Dataset</div>', unsafe_allow_html=True)

display_df = filtered_df.copy()
display_df = human_columns(display_df)
st.dataframe(display_df.sort_values(["NHS Board", "Month"]), use_container_width=True)

csv = display_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Filtered Data as CSV",
    data=csv,
    file_name="filtered_patient_health_outcomes_dashboard_data.csv",
    mime="text/csv"
)