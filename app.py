
import streamlit as st
import pandas as pd
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

# Application title
st.title("📊 Customer Churn Prediction Dashboard")

st.write(
    "Analyze customer information and identify "
    "customers who may leave the company."
)

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("customer_data.csv")

df = load_data()

# Upload another customer dataset
st.sidebar.header("Upload Customer Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

# Check required columns
required_columns = [
    "CustomerID", "Tenure", "MonthlyCharges",
    "Contract", "Complaints",
    "PaymentDelays", "UsageDecline"
]

if not all(col in df.columns for col in required_columns):
    st.error("Uploaded file is missing required columns.")
    st.stop()

# Calculate customer risk score
def calculate_risk(row):

    score = 0

    if row["Complaints"] >= 3:
        score += 30

    if row["PaymentDelays"] >= 2:
        score += 25

    if row["Contract"] == "Month-to-month":
        score += 25

    if row["UsageDecline"] == "Yes":
        score += 20

    return score

df["RiskScore"] = df.apply(calculate_risk, axis=1)

# Classify customer risk
def risk_category(score):

    if score >= 70:
        return "High Risk"

    elif score >= 40:
        return "Medium Risk"

    else:
        return "Low Risk"

df["ChurnRisk"] = df["RiskScore"].apply(risk_category)

# Sidebar filters
st.sidebar.header("Dashboard Filters")

risk_filter = st.sidebar.multiselect(
    "Select Risk Category",
    ["High Risk", "Medium Risk", "Low Risk"],
    default=["High Risk", "Medium Risk", "Low Risk"]
)

filtered_df = df[
    df["ChurnRisk"].isin(risk_filter)
]

# KPI dashboard
st.subheader("Customer Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", len(df))

col2.metric(
    "High Risk",
    len(df[df["ChurnRisk"] == "High Risk"])
)

col3.metric(
    "Medium Risk",
    len(df[df["ChurnRisk"] == "Medium Risk"])
)

col4.metric(
    "Low Risk",
    len(df[df["ChurnRisk"] == "Low Risk"])
)

st.divider()

# Customer risk table
st.subheader("Customer Risk Analysis")

st.dataframe(
    filtered_df,
    use_container_width=True
)

# Visualizations
st.subheader("Churn Risk Visualization")

col1, col2 = st.columns(2)

with col1:

    risk_counts = filtered_df["ChurnRisk"].value_counts()

    fig1 = px.pie(
        values=risk_counts.values,
        names=risk_counts.index,
        title="Customer Risk Distribution",
        hole=0.4
    )

    st.plotly_chart(fig1, use_container_width=True)

with col2:

    fig2 = px.bar(
        filtered_df,
        x="CustomerID",
        y="RiskScore",
        color="ChurnRisk",
        title="Customer-wise Risk Score"
    )

    st.plotly_chart(fig2, use_container_width=True)

# High-risk customers
st.subheader("Customers Requiring Attention")

high_risk = df[
    df["ChurnRisk"] == "High Risk"
]

st.dataframe(
    high_risk,
    use_container_width=True
)

# Business recommendations
st.subheader("Business Recommendations")

if len(high_risk) > 0:

    st.warning("High-risk customers identified.")

    st.write("1. Contact customers through phone calls.")
    st.write("2. Provide special discounts.")
    st.write("3. Resolve pending complaints.")
    st.write("4. Offer suitable subscription plans.")

else:

    st.success("No high-risk customers identified.")

# Download customer report
csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Customer Risk Report",
    data=csv,
    file_name="customer_churn_report.csv",
    mime="text/csv"
)

st.caption(
    "Risk scores use predefined business rules, "
    "not a trained Machine Learning model."
)
