import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import pickle
import joblib
from sqlalchemy import create_engine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from openai import OpenAI

# --------------------------------------------------
# Page Config
# --------------------------------------------------

st.set_page_config(
    page_title="Blinkit Unified Decision Platform",
    layout="wide"
)

st.title("🚀 Blinkit Unified Decision Platform")

# --------------------------------------------------
# Database Connection
# --------------------------------------------------

@st.cache_resource
def get_connection():

    engine = create_engine(
        "postgresql://blinkit_final_user:sNJOqsAVACwoAaJU4VVCA74ccL3vtZHP@dpg-d6qhs1h4tr6s73fps0g0-a.singapore-postgres.render.com/blinkit_final"
    )

    return engine


# --------------------------------------------------
# Load Master Data
# --------------------------------------------------

@st.cache_data
def load_data():

    engine = get_connection()

    query = """
    SELECT *
    FROM blinkit_master_dashboard
    ORDER BY date
    """

    df = pd.read_sql(query, engine)

    return df


df = load_data()

# --------------------------------------------------
# Sidebar Navigation
# --------------------------------------------------

page = st.sidebar.selectbox(
    "Select Module",
    [
        "Marketing Dashboard",
        "Delay Predictor",
        "AI Business Assistant"
    ]
)

# ==================================================
# 1️⃣ MARKETING DASHBOARD
# ==================================================

if page == "Marketing Dashboard":

    st.header("📊 Marketing Analytics Dashboard")

    # Date Filter

    start_date = st.sidebar.date_input("Start Date", df['date'].min())
    end_date = st.sidebar.date_input("End Date", df['date'].max())

    filtered_df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]

    # KPIs

    revenue = filtered_df['total_revenue'].sum()
    spend = filtered_df['spend'].sum()
    avg_delay = filtered_df['avg_delay_minutes'].mean()

    roas = revenue/spend if spend != 0 else 0

    col1,col2,col3,col4 = st.columns(4)

    col1.metric("💰 Revenue", f"₹{revenue:,.0f}")
    col2.metric("📢 Ad Spend", f"₹{spend:,.0f}")
    col3.metric("📈 ROAS", f"{roas:.2f}x")
    col4.metric("🚚 Avg Delay", f"{avg_delay:.1f} mins")

    st.markdown("---")

    # Dual Axis Chart

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=filtered_df['date'],
            y=filtered_df['total_revenue'],
            name="Revenue",
            line=dict(color="green", width=3)
        )
    )

    fig.add_trace(
        go.Bar(
            x=filtered_df['date'],
            y=filtered_df['spend'],
            name="Ad Spend",
            marker_color="red",
            yaxis="y2"
        )
    )

    fig.update_layout(
        title="Revenue vs Ad Spend",
        yaxis=dict(title="Revenue"),
        yaxis2=dict(
            title="Ad Spend",
            overlaying="y",
            side="right"
        )
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("⚠ Campaign Alerts")

    low_roas = filtered_df[filtered_df['roas'] < 2]

    if len(low_roas) > 0:

        st.warning("Some campaigns have ROAS < 2")

        st.dataframe(low_roas)

    else:

        st.success("All campaigns performing well")


# ==================================================
# 2️⃣ DELIVERY DELAY PREDICTOR
# ==================================================

elif page == "Delay Predictor":

    st.header("🚚 Delivery Delay Risk Predictor")

    # Load trained model
    model = joblib.load("delivery_delay_model.pkl")

    hour = st.slider("Order Hour",0,23,18)

    day = st.selectbox(
    "Day of Week",
    ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    )

    region = st.selectbox(
    "Region",
    ["Indiranagar","Whitefield","Koramangala"]
    )

    day_map = {
    "Monday":0,
    "Tuesday":1,
    "Wednesday":2,
    "Thursday":3,
    "Friday":4,
    "Saturday":5,
    "Sunday":6
    }

    data = pd.DataFrame({

    "order_hour":[hour],
    "day_of_week":[day_map[day]],

    "area_encoded":[region]

    })

    if st.button("Predict Delay Risk"):

        prob = model.predict_proba(data)[0][1]

        if prob > 0.7:

            st.error(f"⚠ High Delay Risk ({prob*100:.0f}%)")

        elif prob > 0.4:

            st.warning(f"⚠ Medium Delay Risk ({prob*100:.0f}%)")

        else:

            st.success(f"✅ Low Delay Risk ({prob*100:.0f}%)")


# ==================================================
# 3️⃣ AI BUSINESS ASSISTANT
# ==================================================

else:

    st.header("🤖 AI Business Assistant")

    question = st.text_input("Ask a business question")

    if question:

        client = OpenAI(api_key="Your_Key")

        prompt = f"""
        You are a business analyst for Blinkit.

        Dataset Summary:
        Revenue: {df['total_revenue'].sum()}
        Ad Spend: {df['spend'].sum()}

        Question:
        {question}

        Answer with insights.
        """

        response = client.chat.completions.create(

            model="gpt-3.5-turbo",

            messages=[
                {"role":"system","content":"You are a data analyst"},
                {"role":"user","content":prompt}
            ]
        )

        answer = response.choices[0].message.content

        st.write(answer)