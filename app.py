import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import accuracy_score
import pickle
import os

st.set_page_config(
    page_title="Product Sales Data Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------------------------
# CLEAN LIGHT BI THEME
# ---------------------------------------------------
st.markdown("""
<style>

/* Main App Background */
.stApp {
    background: linear-gradient(180deg, #F8FAFC 0%, #EEF4FF 100%);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
}

section[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}

/* Main Banner */
.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1D4ED8 55%, #2563EB 100%);
    padding: 30px 34px;
    border-radius: 24px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.24);
}

.hero-title {
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero-subtitle {
    font-size: 16px;
    color: #DBEAFE;
}

/* KPI Cards */
div[data-testid="metric-container"] {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 18px;
    border: 1px solid #DDE7F3;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
}

/* KPI Labels */
div[data-testid="metric-container"] label {
    font-size: 15px;
    color: #334155;
    font-weight: 700;
}

/* KPI Values */
div[data-testid="metric-container"] div {
    color: #0F172A;
}

/* Custom Section Cards */
.custom-card {
    background-color: #FFFFFF;
    padding: 18px 22px;
    border-radius: 18px;
    border-left: 6px solid #2563EB;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.07);
    margin-bottom: 18px;
}

/* Section Labels */
.section-label {
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #2563EB;
    font-weight: 800;
}

/* Section Titles */
.section-title {
    font-size: 24px;
    font-weight: 800;
    color: #0F172A;
    margin-top: 4px;
}

/* Section Text */
.section-text {
    color: #475569;
    font-size: 15px;
}

/* Headers */
h1, h2, h3 {
    color: #0F172A;
}

/* Container spacing */
.block-container {
    padding-top: 1.5rem;
}

</style>
""", unsafe_allow_html=True)
# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/web_server_logs.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Hour"] = pd.to_datetime(df["Time"], format="%H:%M:%S").dt.hour
    return df

df = load_data()

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------
st.sidebar.title("Sales Intelligence Control")

page = st.sidebar.radio(
    "Navigate",
    [
        "Executive Summary",
        "Web Log Traffic Analysis",
        "Software Solution Performance",
        "Marketing and Sales Analysis",
        "Predictive Analytics",
        "Server Response Analysis",
        "Dataset Explorer",
        "Help and User Guide"
    ],
    help="Use this menu to move between the dashboard sections."
)

layout_mode = st.sidebar.radio(
    "Chart Layout",
    ["Grid View", "List View", "Focus View"],
    help="Choose how charts should be displayed. Focus View is useful when presenting one chart at a time."
)

with st.sidebar.expander("🔎 Filter Analysis", expanded=True):
    selected_country = st.multiselect(
        "Country",
        options=sorted(df["Country"].unique()),
        default=[],
        placeholder="Select countries",
        help="Select one or more countries to analyse website traffic, conversions and engagement."
    )

    selected_campaign = st.multiselect(
        "Campaign Source",
        options=sorted(df["Campaign_Source"].unique()),
        default=[],
        placeholder="Select campaigns",
        help="Select one or more marketing channels to compare campaign performance."
    )

    selected_product = st.multiselect(
        "Software Solution",
        options=sorted(df["Product_Viewed"].unique()),
        default=[],
        placeholder="Select software solutions",
        help="Select software products to analyse product interest and sales conversion."
    )

    selected_request = st.multiselect(
        "Request Type",
        options=sorted(df["Request_Type"].unique()),
        default=[],
        placeholder="Select request types",
        help="Select request categories such as demo requests, pricing visits or AI assistant requests."
    )

selected_country = df["Country"].unique() if len(selected_country) == 0 else selected_country
selected_campaign = df["Campaign_Source"].unique() if len(selected_campaign) == 0 else selected_campaign
selected_product = df["Product_Viewed"].unique() if len(selected_product) == 0 else selected_product
selected_request = df["Request_Type"].unique() if len(selected_request) == 0 else selected_request

filtered_df = df[
    (df["Country"].isin(selected_country)) &
    (df["Campaign_Source"].isin(selected_campaign)) &
    (df["Product_Viewed"].isin(selected_product)) &
    (df["Request_Type"].isin(selected_request))
]

if filtered_df.empty:
    st.error("No records match the selected filters.")
    st.info("Recovery suggestion: remove one or more filters, select broader categories, or refresh the dashboard to return to the full dataset.")
    st.stop()

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">
         Product Sales Intelligence Command Centre
    </div>

    <div class="hero-subtitle">
        IIS Web Server Analytics • Predictive Sales Intelligence • Marketing Performance • AI Virtual Assistant Engagement
    </div>
</div>
""", unsafe_allow_html=True)
# ---------------------------------------------------
# CURRENT ANALYSIS SCOPE
# ---------------------------------------------------
def display_filter_text(label, selected_values, full_values):
    selected_values = list(selected_values)
    full_values = list(full_values)

    if len(selected_values) == len(full_values):
        return f"{label}: All"

    return f"{label}: {', '.join(selected_values)}"

with st.expander("📌 Current Analysis Scope", expanded=True):
    scope1, scope2 = st.columns(2)

    scope1.info(display_filter_text("Countries", selected_country, df["Country"].unique()))
    scope1.info(display_filter_text("Campaign Sources", selected_campaign, df["Campaign_Source"].unique()))

    scope2.info(display_filter_text("Software Solutions", selected_product, df["Product_Viewed"].unique()))
    scope2.info(display_filter_text("Request Types", selected_request, df["Request_Type"].unique()))

# ---------------------------------------------------
# KPI CALCULATIONS
# ---------------------------------------------------
total_requests = len(filtered_df)
demo_requests = int(filtered_df["Demo_Request"].sum())
webinar_requests = int(filtered_df["Webinar_Request"].sum())
ai_requests = int(filtered_df["AI_Assistant_Request"].sum())
conversions = int(filtered_df["Lead_Converted"].sum())
conversion_rate = (conversions / total_requests * 100) if total_requests else 0
avg_response = filtered_df["Response_Time_ms"].mean()
avg_session = filtered_df["Session_Duration_seconds"].mean()
estimated_revenue = conversions * 1200

# ---------------------------------------------------
# KPI ALERTS
# ---------------------------------------------------
if conversion_rate < 20:
    st.error("⚠ Sales conversion rate is below the recommended target.")
elif conversion_rate >= 30:
    st.success("✅ Sales conversion rate is performing strongly.")

if avg_response > 2000:
    st.warning("⚠ High IIS web server response time detected.")

if ai_requests > 700:
    st.info("🤖 High engagement with the AI-powered virtual assistant was detected.")

# ---------------------------------------------------
# KPI CARDS
# ---------------------------------------------------
kpi1, kpi2, kpi3 = st.columns(3)
kpi1.metric("Total Website Requests", f"{total_requests:,}")
kpi2.metric("Schedule Demo Requests", f"{demo_requests:,}")
kpi3.metric("Promotional Event Requests", f"{webinar_requests:,}")

kpi4, kpi5, kpi6 = st.columns(3)
kpi4.metric("AI Virtual Assistant Requests", f"{ai_requests:,}")
kpi5.metric("Converted Sales Leads", f"{conversions:,}")
kpi6.metric("Sales Conversion Rate", f"{conversion_rate:.2f}%")

kpi7, kpi8 = st.columns(2)
kpi7.metric("Estimated Revenue Potential", f"P{estimated_revenue:,.2f}")
kpi8.metric("Average Session Duration", f"{avg_session:.2f} sec")

st.divider()

# ---------------------------------------------------
# CHART FUNCTIONS
# ---------------------------------------------------
def chart_country():
    data = filtered_df["Country"].value_counts().reset_index()
    data.columns = ["Country", "Requests"]
    return px.bar(data, x="Country", y="Requests", title="Website Requests by Country", color="Requests")

def chart_request_type():
    data = filtered_df["Request_Type"].value_counts().reset_index()
    data.columns = ["Request Type", "Count"]
    return px.pie(data, names="Request Type", values="Count", title="Website Request Type Distribution")

def chart_campaign():
    data = filtered_df.groupby("Campaign_Source")["Lead_Converted"].sum().reset_index()
    return px.bar(data, x="Campaign_Source", y="Lead_Converted", title="Converted Sales Leads by Campaign Source", color="Lead_Converted")

def chart_product():
    data = filtered_df["Product_Viewed"].value_counts().reset_index()
    data.columns = ["Software Solution", "Requests"]
    return px.bar(data, x="Software Solution", y="Requests", title="Software Solution Interest Analysis", color="Requests")

def chart_trend():
    data = filtered_df.groupby("Date").size().reset_index(name="Requests")
    return px.line(data, x="Date", y="Requests", title="Daily IIS Web Server Traffic Trend")

def chart_hourly():
    data = filtered_df.groupby("Hour").size().reset_index(name="Requests")
    return px.line(data, x="Hour", y="Requests", title="Website Requests by Hour")

def chart_status():
    data = filtered_df["Status_Code"].value_counts().reset_index()
    data.columns = ["HTTP Status Code", "Count"]
    return px.bar(data, x="HTTP Status Code", y="Count", title="IIS HTTP Status Code Analysis")

def chart_funnel():
    stages = [
        "Website Visits",
        "Product Requests",
        "Schedule Demo Requests",
        "Consultation Requests",
        "Converted Sales Leads"
    ]

    values = [
        total_requests,
        len(filtered_df[filtered_df["Request_Type"] != "Homepage Visit"]),
        demo_requests,
        len(filtered_df[filtered_df["Request_Type"] == "Consultation Request"]),
        conversions
    ]

    fig = go.Figure(go.Funnel(y=stages, x=values))
    fig.update_layout(title="Sales Conversion Funnel")
    return fig

def chart_segmentation():
    seg_df = filtered_df.copy()

    def classify_user(row):
        if row["Demo_Request"] == 1 or row["Request_Type"] == "Consultation Request":
            return "High Intent User"
        elif row["Session_Duration_seconds"] >= 400 or row["AI_Assistant_Request"] == 1:
            return "Moderate Intent User"
        else:
            return "Low Engagement User"

    seg_df["User Segment"] = seg_df.apply(classify_user, axis=1)

    data = seg_df["User Segment"].value_counts().reset_index()
    data.columns = ["User Segment", "Count"]

    return px.pie(data, names="User Segment", values="Count", title="User Behaviour Segmentation")

def chart_map():
    country_coordinates = {
        "Botswana": {"lat": -22.3285, "lon": 24.6849},
        "South Africa": {"lat": -30.5595, "lon": 22.9375},
        "Namibia": {"lat": -22.9576, "lon": 18.4904},
        "Zimbabwe": {"lat": -19.0154, "lon": 29.1549},
        "Kenya": {"lat": -0.0236, "lon": 37.9062},
        "Nigeria": {"lat": 9.0820, "lon": 8.6753},
        "United Kingdom": {"lat": 55.3781, "lon": -3.4360},
        "United States": {"lat": 37.0902, "lon": -95.7129},
        "Germany": {"lat": 51.1657, "lon": 10.4515}
    }

    data = filtered_df["Country"].value_counts().reset_index()
    data.columns = ["Country", "Requests"]

    data["lat"] = data["Country"].map(lambda x: country_coordinates.get(x, {}).get("lat"))
    data["lon"] = data["Country"].map(lambda x: country_coordinates.get(x, {}).get("lon"))

    return px.scatter_geo(
        data,
        lat="lat",
        lon="lon",
        size="Requests",
        hover_name="Country",
        color="Requests",
        title="Geographic Intelligence Map: Website Requests by Country",
        projection="natural earth"
    )

# ---------------------------------------------------
# LAYOUT RENDERER
# ---------------------------------------------------
def render_charts(charts):
    if layout_mode == "Grid View":
        for i in range(0, len(charts), 2):
            col1, col2 = st.columns(2)

            with col1:
                st.plotly_chart(charts[i], width="stretch")

            if i + 1 < len(charts):
                with col2:
                    st.plotly_chart(charts[i + 1], width="stretch")

    elif layout_mode == "List View":
        for chart in charts:
            st.plotly_chart(chart, width="stretch")

    else:
        selected_chart = st.selectbox(
            "Choose one chart to focus on",
            [chart.layout.title.text for chart in charts],
            help="Select one chart to view in detail."
        )

        for chart in charts:
            if chart.layout.title.text == selected_chart:
                st.plotly_chart(chart, width="stretch")

# ---------------------------------------------------
# AI INSIGHTS
# ---------------------------------------------------
top_country = filtered_df["Country"].value_counts().idxmax()
top_product = filtered_df["Product_Viewed"].value_counts().idxmax()
top_campaign = filtered_df.groupby("Campaign_Source")["Lead_Converted"].sum().idxmax()

# ---------------------------------------------------
# PAGES
# ---------------------------------------------------
if page == "Executive Summary":
    st.markdown("""
    <div class="custom-card">
        <div class="section-label">Strategic Overview</div>
        <div class="section-title">Executive Business Intelligence Summary</div>
        <div class="section-text">
            Review overall sales performance, conversion activity, business recommendations and strategic insights.
        </div>
    </div>
    """, unsafe_allow_html=True)

    insight1, insight2, insight3 = st.columns(3)
    insight1.success(f"🌍 Highest website traffic: {top_country}")
    insight2.success(f"💼 Most requested software solution: {top_product}")
    insight3.success(f"📢 Strongest sales campaign source: {top_campaign}")

    st.markdown("### Business Recommendations")
    st.info(
        f"""
        • Prioritise marketing investment in **{top_country}** because it shows the highest website engagement.

        • Promote **{top_product}** more aggressively because it generated the strongest product interest.

        • Expand **{top_campaign}** campaigns because they produced the highest number of converted sales leads.

        • Use AI virtual assistant engagement as a sales signal because it reflects active customer interest.
        """
    )

    charts = [
        chart_funnel(),
        chart_trend(),
        chart_country(),
        chart_request_type(),
        chart_campaign(),
        chart_segmentation()
    ]
    render_charts(charts)

elif page == "Web Log Traffic Analysis":
    st.markdown("""
    <div class="custom-card">
        <div class="section-label">Traffic Intelligence</div>
        <div class="section-title">IIS Web Server Traffic Analysis</div>
        <div class="section-text">
            Analyse website traffic behaviour, geographic engagement, request activity and traffic trends.
        </div>
    </div>
    """, unsafe_allow_html=True)

    charts = [
        chart_country(),
        chart_map(),
        chart_trend(),
        chart_hourly(),
        chart_request_type()
    ]
    render_charts(charts)

elif page == "Software Solution Performance":
    st.subheader("Software Solution Performance Analysis")
    st.info("Use this page to evaluate software solution interest, product performance and customer engagement.")

    product_summary = filtered_df.groupby("Product_Viewed").agg(
        Requests=("Product_Viewed", "count"),
        Converted_Leads=("Lead_Converted", "sum"),
        Average_Response_Time=("Response_Time_ms", "mean"),
        Average_Session_Duration=("Session_Duration_seconds", "mean")
    ).reset_index()

    product_summary["Conversion_Rate_%"] = (
        product_summary["Converted_Leads"] / product_summary["Requests"] * 100
    ).round(2)

    st.dataframe(product_summary, width="stretch")

    charts = [
        chart_product(),
        chart_request_type(),
        chart_segmentation()
    ]
    render_charts(charts)

elif page == "Marketing and Sales Analysis":
    st.markdown("""
    <div class="custom-card">
        <div class="section-label">Marketing Intelligence</div>
        <div class="section-title">Marketing Campaign and Sales Analysis</div>
        <div class="section-text">
            Compare campaign effectiveness, conversion activity and estimated revenue generation.
        </div>
    </div>
    """, unsafe_allow_html=True)

    campaign_summary = filtered_df.groupby("Campaign_Source").agg(
        Requests=("Campaign_Source", "count"),
        Converted_Leads=("Lead_Converted", "sum"),
        Demo_Requests=("Demo_Request", "sum"),
        Promotional_Event_Requests=("Webinar_Request", "sum"),
        AI_Assistant_Requests=("AI_Assistant_Request", "sum")
    ).reset_index()

    campaign_summary["Estimated_Revenue"] = campaign_summary["Converted_Leads"] * 1200
    campaign_summary["Conversion_Rate_%"] = (
        campaign_summary["Converted_Leads"] / campaign_summary["Requests"] * 100
    ).round(2)

    st.dataframe(campaign_summary, width="stretch")

    charts = [
        chart_campaign(),
        chart_funnel(),
        chart_country(),
        chart_request_type()
    ]
    render_charts(charts)

elif page == "Predictive Analytics":
    st.markdown("""
    <div class="custom-card">
        <div class="section-label">Marketing Intelligence</div>
        <div class="section-title">Marketing Campaign and Sales Analysis</div>
        <div class="section-text">
            Compare campaign effectiveness, conversion activity and estimated revenue generation.
        </div>
    </div>
    """, unsafe_allow_html=True)

    model_df = filtered_df.copy()

    categorical_cols = [
        "Country",
        "Campaign_Source",
        "Product_Viewed",
        "Request_Type",
        "Device_Type",
        "Browser"
    ]

    for col in categorical_cols:
        le = LabelEncoder()
        model_df[col] = le.fit_transform(model_df[col])

    X = model_df[
        [
            "Country",
            "Campaign_Source",
            "Product_Viewed",
            "Request_Type",
            "Session_Duration_seconds",
            "Response_Time_ms"
        ]
    ]

    y = model_df["Lead_Converted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    os.makedirs("models", exist_ok=True)

    with open("models/lead_conversion_model.pkl", "wb") as file:
        pickle.dump(model, file)

    st.success(f"Predictive model trained successfully. Accuracy: {accuracy:.2%}")

    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })

    fig_importance = px.bar(
        feature_importance,
        x="Feature",
        y="Importance",
        title="Lead Conversion Prediction Feature Importance"
    )

    st.plotly_chart(fig_importance, width="stretch")

    anomaly_model = IsolationForest(contamination=0.02, random_state=42)

    anomaly_df = filtered_df.copy()
    anomaly_df["Anomaly"] = anomaly_model.fit_predict(
        anomaly_df[["Session_Duration_seconds", "Response_Time_ms"]]
    )

    anomalies = anomaly_df[anomaly_df["Anomaly"] == -1]

    st.warning(f"{len(anomalies)} unusual traffic patterns detected.")
    st.info("Recovery guidance: unusual traffic patterns should be reviewed against campaign activity, server response behaviour and request type before business decisions are made.")

    anomaly_chart = px.scatter(
        anomaly_df,
        x="Session_Duration_seconds",
        y="Response_Time_ms",
        color="Anomaly",
        title="Anomaly Detection: Session Duration vs Response Time"
    )

    st.plotly_chart(anomaly_chart, width="stretch")

elif page == "Server Response Analysis":
    st.markdown("""
    <div class="custom-card">
        <div class="section-label">Predictive Intelligence</div>
        <div class="section-title">Predictive Lead Conversion Analytics</div>
        <div class="section-text">
            Review machine learning predictions, lead conversion behaviour and anomaly detection insights.
        </div>
    </div>
    """, unsafe_allow_html=True)

    perf1, perf2, perf3 = st.columns(3)

    perf1.metric("Average Response Time", f"{avg_response:.2f} ms")
    perf2.metric("Average Session Duration", f"{avg_session:.2f} sec")
    perf3.metric("Session Duration Standard Deviation", f"{filtered_df['Session_Duration_seconds'].std():.2f}")

    charts = [
        chart_status(),
        chart_hourly()
    ]

    render_charts(charts)

elif page == "Dataset Explorer":
    st.markdown("""
    <div class="custom-card">
        <div class="section-label">Data Exploration</div>
        <div class="section-title">Dataset Explorer</div>
        <div class="section-text">
            Inspect the filtered dataset, validate records and export analytical data.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.dataframe(filtered_df, width="stretch")

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download Filtered Dataset",
        data=csv,
        file_name="filtered_web_server_logs.csv",
        mime="text/csv"
    )

elif page == "Help and User Guide":
    st.markdown("""
    <div class="custom-card">
        <div class="section-label">Support Centre</div>
        <div class="section-title">Help and User Guide</div>
        <div class="section-text">
            Learn how to navigate the dashboard, interpret analytics and recover from common issues.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.info("This page explains how to use the dashboard, interpret the analytics and recover from common issues.")

    st.markdown("""
    ### Dashboard Purpose
    This dashboard analyses simulated IIS web server logs to support software product sales analysis, marketing campaign evaluation and customer engagement monitoring.

    ### How to Use the Filters
    Use the sidebar filters to narrow the analysis by:
    - Country
    - Campaign Source
    - Software Solution
    - Request Type

    Leaving a filter empty means all records in that category are included.

    ### How to Read the KPI Cards
    The KPI cards summarise:
    - Total website requests
    - Demo requests
    - Promotional event requests
    - AI virtual assistant requests
    - Converted sales leads
    - Sales conversion rate
    - Estimated revenue potential

    ### How to Use Chart Layouts
    - **Grid View** shows multiple charts side by side.
    - **List View** displays charts vertically.
    - **Focus View** allows one chart to be selected and analysed at a time.

    ### Predictive Analytics
    The predictive analytics page uses a Random Forest machine learning model to analyse factors that influence lead conversion.

    ### Anomaly Detection
    The anomaly detection function highlights unusual patterns in session duration and response time. These patterns can indicate unusual traffic behaviour, campaign effects or technical performance issues.

    ### Error Recovery
    If no records appear after filtering:
    - remove one or more filters,
    - select broader categories,
    - or refresh the dashboard.

    If charts appear empty:
    - check that the selected filters contain matching records,
    - reset filters,
    - or use the Dataset Explorer to inspect the filtered dataset.

    ### System Limitations and Future Improvements
    This prototype currently uses simulated IIS web server log data stored in CSV and Excel format.

    Future production improvements include:
    - Streamlit Cloud deployment
    - PostgreSQL database integration
    - real-time IIS log streaming
    - role-based authentication
    - cloud hosting using Azure or AWS
    - multi-user access control
    - automated reporting
    """)