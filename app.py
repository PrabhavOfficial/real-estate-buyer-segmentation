import streamlit as st
import pandas as pd
import plotly.express as px

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Real Estate Buyer Segmentation",
    layout="wide"
)

st.title("Machine Learning Based Buyer Segmentation & Investment Profiling")

st.markdown("AI-driven Real Estate Market Intelligence Dashboard")

# =========================
# LOAD DATA
# =========================

df = pd.read_csv("buyer_segments.csv")

# =========================
# SIDEBAR FILTERS
# =========================

st.sidebar.header("Filter Buyers")

country_filter = st.sidebar.multiselect(
    "Select Country",
    options=df['country'].unique(),
    default=df['country'].unique()
)

region_filter = st.sidebar.multiselect(
    "Select Region",
    options=df['region'].unique(),
    default=df['region'].unique()
)

purpose_filter = st.sidebar.multiselect(
    "Acquisition Purpose",
    options=df['acquisition_purpose'].unique(),
    default=df['acquisition_purpose'].unique()
)

client_filter = st.sidebar.multiselect(
    "Client Type",
    options=df['client_type'].unique(),
    default=df['client_type'].unique()
)

# =========================
# APPLY FILTERS
# =========================

filtered_df = df[
    (df['country'].isin(country_filter)) &
    (df['region'].isin(region_filter)) &
    (df['acquisition_purpose'].isin(purpose_filter)) &
    (df['client_type'].isin(client_filter))
]

# =========================
# KPI SECTION
# =========================

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Buyers",
    len(filtered_df)
)

col2.metric(
    "Average Property Price",
    f"${filtered_df['sale_price'].mean():,.0f}"
)

col3.metric(
    "Average Satisfaction",
    round(filtered_df['satisfaction_score'].mean(), 2)
)

# =========================
# CLUSTER DISTRIBUTION
# =========================

st.subheader("Buyer Segment Distribution")

cluster_chart = px.histogram(
    filtered_df,
    x='Buyer_Segment',
    color='Buyer_Segment'
)

st.plotly_chart(cluster_chart, use_container_width=True)

# =========================
# INVESTMENT ANALYSIS
# =========================

st.subheader("Investment Analysis")

investment_chart = px.box(
    filtered_df,
    x='Buyer_Segment',
    y='sale_price',
    color='Buyer_Segment'
)

st.plotly_chart(investment_chart, use_container_width=True)

# =========================
# GEOGRAPHIC ANALYSIS
# =========================

st.subheader("Geographic Buyer Analysis")

geo_chart = px.histogram(
    filtered_df,
    x='country',
    color='Buyer_Segment',
    barmode='group'
)

st.plotly_chart(geo_chart, use_container_width=True)

# =========================
# LOAN ANALYSIS
# =========================

st.subheader("Loan Behavior by Segment")

loan_chart = px.histogram(
    filtered_df,
    x='Buyer_Segment',
    color='loan_applied',
    barmode='group'
)

st.plotly_chart(loan_chart, use_container_width=True)

# =========================
# SATISFACTION ANALYSIS
# =========================

st.subheader("Customer Satisfaction Analysis")

satisfaction_chart = px.box(
    filtered_df,
    x='Buyer_Segment',
    y='satisfaction_score',
    color='Buyer_Segment'
)

st.plotly_chart(satisfaction_chart, use_container_width=True)

# =========================
# DATA TABLE
# =========================

st.subheader("Buyer Segmentation Data")

st.dataframe(filtered_df)

# =========================
# INSIGHTS PANEL
# =========================

st.subheader("Segment Insights")

segment_summary = filtered_df.groupby('Buyer_Segment')[
    ['sale_price', 'Age', 'satisfaction_score']
].mean()

st.dataframe(segment_summary)