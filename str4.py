import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from PIL import Image

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="📱",
    layout="wide"
)

# -------------------------------
# Banner Image (Reduced Height, Full Width)
# -------------------------------
banner = Image.open("banner.png")

# Resize proportionally: width = page width, height smaller
banner = banner.resize((1200, 250))  # Adjust width & height
st.image(banner, use_column_width=True)

st.markdown("### 📱 Human Activity Recognition using Smartphone Sensors")
st.markdown("Predict human activities using smartphone sensor data")
st.markdown("---")

# -------------------------------
# Load Model & Features
# -------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("har_model.pkl")
    features = joblib.load("train_feature_columns.pkl")
    return model, features

model, feature_columns = load_model()

# -------------------------------
# Activity Mapping + Icons
# -------------------------------
activity_map = {
    0: "🪑 Sitting",
    1: "🛏 Laying",
    2: "🧍 Standing",
    3: "🚶 Walking",
    4: "⬇️ Walking Downstairs",
    5: "⬆️ Walking Upstairs"
}

# -------------------------------
# Sidebar: Model Info
# -------------------------------
st.sidebar.title("📈 Model Information")
st.sidebar.info("""
**Algorithm Used:** Machine Learning Classifier  
**Input:** Smartphone Sensor Data  
**Output:** Human Activity  
""")
st.sidebar.metric("🎯 Model Accuracy", "99%")
st.sidebar.metric("📊 Classes", "6 Activities")

# -------------------------------
# Upload CSV
# -------------------------------
uploaded_file = st.file_uploader(
    "📂 Upload Sensor CSV File",
    type=["csv"]
)

# -------------------------------
# Tabs
# -------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["🔍 Preview", "🧠 Prediction",  "📈 Model Info", "📊 Graph"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # -------------------------------
    # TAB 1: Preview
    # -------------------------------
    with tab1:
        st.subheader("📄 Dataset Preview")
        st.dataframe(df.head(120))

    missing_cols = set(feature_columns) - set(df.columns)

    if missing_cols:
        st.error(f"❌ Missing columns: {missing_cols}")
    else:
        X = df[feature_columns]

        # -------------------------------
        # Prediction
        # -------------------------------
        pred_num = model.predict(X)
        pred_labels = [activity_map[p] for p in pred_num]
        df["Predicted_Activity"] = pred_labels

        # -------------------------------
        # TAB 2: Prediction
        # -------------------------------
        with tab2:
            st.subheader("🧠 Predicted Activities")
            st.dataframe(df[["Predicted_Activity"]].head(120))

        # -------------------------------
        # TAB 3: Graph
        # -------------------------------
        with tab4:
            st.subheader("📊 Activity Distribution")

            counts = df["Predicted_Activity"].value_counts()

            color_map = {
                "🪑 Sitting": "#1f77b4",
                "🛏 Laying": "#ff7f0e",
                "🧍 Standing": "#2ca02c",
                "🚶 Walking": "#d62728",
                "⬇️ Walking Downstairs": "#9467bd",
                "⬆️ Walking Upstairs": "#8c564b"
            }

            colors = [color_map.get(a, "#7f7f7f") for a in counts.index]

            fig, ax = plt.subplots(figsize=(9, 5))
            bars = ax.bar(counts.index, counts.values, color=colors)

            ax.set_xlabel("Activity")
            ax.set_ylabel("Count")
            ax.set_title("Predicted Activity Count")
            ax.set_xticklabels(counts.index, rotation=30, ha="right")

            # Add numbers on top of bars
            for bar in bars:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    str(bar.get_height()),
                    ha="center",
                    va="bottom"
                )

            st.pyplot(fig)

        # -------------------------------
        # TAB 4: Model Info
        # -------------------------------
        with tab3:
            st.markdown("""
            ### 📈 Model Performance
            - **Accuracy:** 99%
            - **Dataset:** Smartphone Sensor Dataset
            - **Activities:**  
              - 🪑 Sitting  
              - 🛏 Laying  
              - 🧍 Standing  
              - 🚶 Walking  
              - ⬇️ Walking Downstairs  
              - ⬆️ Walking Upstairs
            """)

        # -------------------------------
        # Download Button
        # -------------------------------
        st.download_button(
            "⬇️ Download Predictions",
            df.to_csv(index=False),
            "har_predictions.csv",
            "text/csv"
        )

else:
    st.info("👆 Upload a CSV file to start prediction")

