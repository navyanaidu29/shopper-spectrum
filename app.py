import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")

@st.cache_data
def load_data():
    cols = ["InvoiceNo", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
    df = pd.read_csv("online_retail.csv.gz.gz", usecols=cols, encoding="ISO-8859-1")
    df = df.dropna(subset=["CustomerID", "Description"])
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["Description"] = df["Description"].str.strip()
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    return df

@st.cache_resource
def build_models(df):
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
    )
    scaler = StandardScaler()
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(scaler.fit_transform(rfm))

    summary = rfm.groupby("Cluster").mean()
    high_val = summary["Monetary"].idxmax()
    at_risk = summary["Recency"].idxmax()
    rem = [c for c in summary.index if c not in (high_val, at_risk)]
    regular = summary.loc[rem, "Frequency"].idxmax()
    occasional = [c for c in rem if c != regular][0]
    names = {high_val: "High-Value Customer", regular: "Regular Customer", occasional: "Occasional Shopper", at_risk: "At-Risk Customer"}
    rfm["Segment"] = rfm["Cluster"].map(names)

    top_items = df["Description"].value_counts().head(600).index
    pivot = df[df["Description"].isin(top_items)].pivot_table(index="Description", columns="CustomerID", values="Quantity", fill_value=0)
    sim = pd.DataFrame(cosine_similarity(pivot), index=pivot.index, columns=pivot.index)
    return rfm, scaler, kmeans, names, sim

df = load_data()
rfm, scaler, kmeans, names, sim = build_models(df)

st.sidebar.title("🛒 Shopper Spectrum")
page = st.sidebar.radio("Navigate", ["Home", "Dashboard (EDA)", "Product Recommendation", "Customer Segmentation"])

if page == "Home":
    st.title("🛒 Shopper Spectrum: E-Commerce Analytics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"${df['TotalPrice'].sum():,.0f}")
    c2.metric("Active Customers", f"{df['CustomerID'].nunique():,}")
    c3.metric("Unique Products", f"{df['Description'].nunique():,}")
    c4.metric("Total Orders", f"{df['InvoiceNo'].nunique():,}")
    st.info("Use the sidebar on the left to open the Dashboard, Product Recommendation, or Customer Segmentation pages.")

elif page == "Dashboard (EDA)":
    st.title("📊 E-Commerce Dashboard")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top 10 Countries")
        st.bar_chart(df["Country"].value_counts().head(10))
    with col2:
        st.subheader("Top 10 Selling Products")
        st.bar_chart(df.groupby("Description")["Quantity"].sum().sort_values(ascending=False).head(10))
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Monthly Revenue")
        st.line_chart(df.set_index("InvoiceDate").resample("ME")["TotalPrice"].sum())
    with col4:
        st.subheader("Customer Segments")
        st.bar_chart(rfm["Segment"].value_counts())

elif page == "Product Recommendation":
    st.title("🎯 Product Recommendation")
    product = st.selectbox("Select a Product", sorted(sim.index.tolist()))
    if st.button("Get Recommendations"):
        scores = sim[product].drop(product).sort_values(ascending=False).head(5)
        for i, (item, score) in enumerate(scores.items(), 1):
            st.write(f"**{i}. {item}** — Similarity: `{score:.2f}`")

elif page == "Customer Segmentation":
    st.title("👥 Customer Segmentation")
    r = st.number_input("Recency (days)", min_value=0, value=30)
    f = st.number_input("Frequency (orders)", min_value=1, value=5)
    m = st.number_input("Monetary (spend)", min_value=0.0, value=1200.0)
    if st.button("Predict Cluster"):
        pred = kmeans.predict(scaler.transform([[r, f, m]]))[0]
        st.success(f"Predicted Segment: **{names[pred]}**")
