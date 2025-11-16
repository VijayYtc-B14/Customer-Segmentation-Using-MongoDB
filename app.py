import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # <-- IMPORT FOR 3D PLOTTING
from pymongo import MongoClient
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ===========================================
# CONNECT TO MONGODB
# ===========================================
def connect_db():
    client = MongoClient(
        "mongodb+srv://vijayjyadav17_db_user:m6wYdc90ull8PWIT@cluster0.vyi588e.mongodb.net/"
    )
    db = client["BDA"]  # ✔ Correct DB
    return db


# ===========================================
# LOAD DATA
# ===========================================
@st.cache_data
def load_data(_db):
    collection = _db["Customer"]  # ✔ Correct Collection
    cursor = list(collection.find())

    if len(cursor) == 0:
        st.error("No data found in BDA.Customer!")
        return pd.DataFrame()

    df = pd.DataFrame(cursor)

    # Remove MongoDB ID column
    if "_id" in df.columns:
        df = df.drop("_id", axis=1)

    # Parse customer join date
    if "Dt_Customer" in df.columns:
        try:
            df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], format="%d-%m-%Y")
        except:
            df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"])

        df["Customer_Year"] = df["Dt_Customer"].dt.year

    return df


db = connect_db()
df = load_data(db)

st.title("Retail Analytics Dashboard — Customer Insights")

# ===========================================
# FIX / CREATE DERIVED COLUMNS
# ===========================================
if not df.empty:

    # Fix age
    if "Year_Birth" in df.columns:
        df["Age"] = 2025 - df["Year_Birth"]

    # Total spending (✔ matches your dataset)
    spending_cols = [
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds",
    ]

    df["TotalSpending"] = df[spending_cols].sum(axis=1)

    # Total Children
    df["TotalChildren"] = df["Kidhome"] + df["Teenhome"]

    # Customer lifetime in days
    df["Customer_Lifetime_Days"] = (
        pd.Timestamp.now() - df["Dt_Customer"]
    ).dt.days

    st.subheader("📀 Raw Customer Data")
    st.dataframe(df.head())

    # ===========================================
    # VISUALIZATION — Spending Distribution
    # ===========================================
    st.subheader("💰 Spending Distribution")

    plt.figure(figsize=(8, 4))
    plt.hist(df["TotalSpending"])
    plt.xlabel("Total Spending")
    plt.ylabel("Count")
    st.pyplot(plt)

    # ===========================================
    # CUSTOMER AGE DISTRIBUTION
    # ===========================================
    st.subheader("👤 Age Distribution")

    plt.figure(figsize=(8, 4))
    plt.hist(df["Age"])
    plt.xlabel("Age")
    plt.ylabel("Count")
    st.pyplot(plt)

    # ===========================================
    # CLUSTERING (K-Means)
    # ===========================================
    st.subheader("🔍 Customer Segmentation (K-Means)")

    try:
        features = df[["Age", "TotalSpending", "Customer_Lifetime_Days"]]
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(features)

        kmeans = KMeans(n_clusters=4, random_state=42)
        df["Cluster"] = kmeans.fit_predict(scaled_data)

        st.success("Clustering completed successfully!")

        st.dataframe(df[["Age", "TotalSpending", "Customer_Lifetime_Days", "Cluster"]].head())

        # Cluster Plot (2D)
        st.write("### 2D Cluster View (Age vs. Spending)")
        plt.figure(figsize=(8, 5))
        plt.scatter(df["Age"], df["TotalSpending"], c=df["Cluster"], cmap='viridis', alpha=0.7)
        plt.xlabel("Age")
        plt.ylabel("Total Spending")
        plt.colorbar(label='Cluster')
        st.pyplot(plt)

        # ===========================================
        # ✨ NEW CREATIVE VIZ — 3D CLUSTER PLOT
        # ===========================================
        st.write("### 💎 3D Cluster View (All Features)")
        st.info("Visualizing all 3 features used for clustering: Age, Spending, and Lifetime.")
        
        fig_3d = plt.figure(figsize=(10, 8))
        ax = fig_3d.add_subplot(111, projection='3d')

        # Scatter plot
        scatter = ax.scatter(
            df["Customer_Lifetime_Days"], # X-axis
            df["TotalSpending"],          # Y-axis
            df["Age"],                    # Z-axis
            c=df["Cluster"],              # Color by cluster
            cmap='viridis',               # Colormap
            s=50,                         # Marker size
            alpha=0.6                     # Transparency
        )

        # Labels and Title
        ax.set_title("3D Customer Segmentation", fontsize=16)
        ax.set_xlabel("Customer Lifetime (Days)")
        ax.set_ylabel("Total Spending")
        ax.set_zlabel("Age")

        # Add a color bar
        fig_3d.colorbar(scatter, ax=ax, shrink=0.5, label='Cluster')

        st.pyplot(fig_3d) # Pass the figure object


    except Exception as e:
        st.error(f"Clustering failed: {e}")

else:
    st.warning("No data loaded from MongoDB.")