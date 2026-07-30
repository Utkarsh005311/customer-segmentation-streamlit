import os
import  plotly.express as px
print("Current Working Directory:", os.getcwd())
print("Files in Current Directory:", os.listdir())
import streamlit as st
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🛍",
    layout="wide"
)
st.title("🛍 Customer Segmentation Dashboard")
st.write("Upload an Online Retail dataset to perform customer segmentation using RFM Analysis and K-Means Clustering.")
import streamlit as st
import pandas as pd
import joblib
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "kmeans_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    # Check required columns
    required_columns = [
        "Invoice",
        "InvoiceDate",
        "Customer ID",
        "Quantity",
        "Price"
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        st.error(f"❌ Missing required columns: {', '.join(missing)}")
        st.stop()

    st.success("✅ Dataset Uploaded Successfully!")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())
def process_data(df):
    # Data Cleaning
    df = df.dropna(subset=["Customer ID"])
    df = df.drop_duplicates()
    df = df[df["Quantity"] > 0]
    df = df[df["Price"] > 0]

    # Create TotalAmount
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["TotalAmount"] = df["Quantity"] * df["Price"]

    # Create RFM
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("Customer ID").agg({
        "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
        "Invoice": "nunique",
        "TotalAmount": "sum"
    })

    rfm.columns = ["Recency", "Frequency", "Monetary"]

    # Scale
    rfm_scaled = pd.DataFrame(
        scaler.transform(rfm),
        columns=["Recency", "Frequency", "Monetary"],
        index=rfm.index
    )

    # Predict Cluster
    rfm["Cluster"] = model.predict(rfm_scaled)
    cluster_names = {
    0: "Regular Customers",
    1: "Lost Customers",
    2: "VIP Customers"
    }
    rfm["Customer Segment"] = rfm["Cluster"].map(cluster_names)
    return rfm
if uploaded_file is not None:

    if st.button("Run Segmentation"):

        try:
            rfm = process_data(df)

            st.success("Segmentation Completed!")

            st.subheader("Customer Segments")

            st.dataframe(rfm)
            col1, col2, col3 = st.columns(3)
            
            col1.metric(
                "👥 Total Customers",
                len(rfm)
            )
            
            col2.metric(
                "💰 Total Revenue",
                f"${rfm['Monetary'].sum():,.2f}"
            )
            
            col3.metric(
                "👑 VIP Customers",
                len(rfm[rfm["Customer Segment"] == "VIP Customers"])
            )
            st.subheader("🥧 Customer Segment Distribution")
            
            fig = px.pie(
                rfm,
                names="Customer Segment",
                title="Customer Segments"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            st.subheader("📈 Customer Segmentation Scatter Plot")
            
            fig = px.scatter(
                rfm,
                x="Frequency",
                y="Monetary",
                color="Customer Segment",
                hover_data=["Recency"],
                title="Frequency vs Monetary"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            st.subheader("📊 Customers in Each Segment")
            
            segment_count = (
                rfm["Customer Segment"]
                .value_counts()
                .reset_index()
            )
            
            segment_count.columns = ["Customer Segment", "Customers"]
            
            fig = px.bar(
                segment_count,
                x="Customer Segment",
                y="Customers",
                color="Customer Segment",
                text="Customers"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            st.subheader("📋 Segment Summary")
            
            summary = (
                rfm.groupby("Customer Segment")
                .agg({
                    "Recency": "mean",
                    "Frequency": "mean",
                    "Monetary": "mean"
                })
                .round(2)
            )
            
            st.dataframe(summary)
            st.subheader("📄 Customer Segmentation Results")
            
            st.dataframe(rfm)
            csv = rfm.to_csv(index=False)
            
            st.download_button(
                label="📥 Download Customer Segmentation Results",
                data=csv,
                file_name="customer_segments.csv",
                mime="text/csv"
            )
            st.subheader("🔍 Search Customer")
            
            customer_id = st.text_input("Enter Customer ID")
            
            if customer_id:
            
                try:
            
                    customer = rfm.loc[[float(customer_id)]]
            
                    st.dataframe(customer)
            
                except:
            
                    st.error("Customer ID Not Found")
            st.subheader("👑 Top 10 VIP Customers")
            
            vip = (
                rfm[rfm["Customer Segment"] == "VIP Customers"]
                .sort_values("Monetary", ascending=False)
                .head(10)
            )
            
            st.dataframe(vip)
            st.subheader("⚠️ Lost Customers")
            
            lost = (
                rfm[rfm["Customer Segment"] == "Lost Customers"]
                .sort_values("Recency", ascending=False)
                .head(10)
            )
            
            st.dataframe(lost)
            st.success("✅Customer Segmentation Dashboard Generated Successfully!")
    
        except Exception as e:
                st.exception(e)
            