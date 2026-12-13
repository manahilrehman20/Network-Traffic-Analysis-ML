
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Network Traffic Analysis",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "results" / "friday_ddos_cleaned.csv"
MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"
COMPARISON_PATH = BASE_DIR / "results" / "model_comparison.csv"

# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    saved_data = joblib.load(MODEL_PATH)
    return saved_data["model"], saved_data["features"]

try:
    df = load_data()
    model, features = load_model()

except FileNotFoundError as e:
    st.error(f"Required file not found: {e}")
    st.stop()

except Exception as e:
    st.error(f"Error loading project files: {e}")
    st.stop()

# ==========================================
# 3. SIDEBAR
# ==========================================

st.sidebar.title("🛡️ Net Traffic Analysis")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard Overview", "Traffic Analysis", "Model Performance", "Traffic Prediction"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Machine Learning Based Classification\n\n"
    "Classes: BENIGN and DDoS\n\n"
    "Model: Random Forest"
)

# ==========================================
# 4. DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.title("🛡️ Network Traffic Analysis Dashboard")

    st.markdown(
        "Machine Learning Based Classification of BENIGN and DDoS Traffic"
    )

    st.markdown("---")

    total_records = len(df)
    benign_count = int((df["Label"] == "BENIGN").sum())
    ddos_count = int((df["Label"] == "DDoS").sum())

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("BENIGN Traffic", f"{benign_count:,}")
    col3.metric("DDoS Traffic", f"{ddos_count:,}")
    col4.metric("Selected Features", len(features))

    st.markdown("---")

    st.subheader("Traffic Class Distribution")

    distribution = (
        df["Label"].value_counts()
        .rename_axis("Traffic Class")
        .reset_index(name="Records")
    )

    fig = px.pie(
        distribution,
        names="Traffic Class",
        values="Records",
        color="Traffic Class",
        color_discrete_map={
            "BENIGN": "#2196F3",
            "DDoS": "#EF4444"
        },
        hole=0.45
    )

    fig.update_layout(
        template="plotly_dark",
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Project Information")

    st.write("""
    This project uses the CICIDS2017 dataset to classify network
    traffic into BENIGN and DDoS categories.

    Data preprocessing, feature selection, model training,
    evaluation, and individual traffic prediction were performed.
    """)

    st.caption("Note: This dashboard analyzes an offline labelled dataset. It does not monitor live network traffic.")

# ==========================================
# 5. TRAFFIC ANALYSIS
# ==========================================

elif page == "Traffic Analysis":

    st.title("Traffic Analysis")

    st.subheader("Dataset Information")

    st.write(f"Total records: {len(df):,}")
    st.write(f"Total columns: {len(df.columns)}")
    st.write(f"Missing values: {int(df.isnull().sum().sum())}")
    st.write(f"Duplicate records: {int(df.duplicated().sum())}")

    st.markdown("---")

    st.subheader("Traffic Distribution")

    counts = df["Label"].value_counts().reset_index()
    counts.columns = ["Traffic Class", "Records"]

    fig = px.bar(
        counts,
        x="Traffic Class",
        y="Records",
        color="Traffic Class",
        color_discrete_map={
            "BENIGN": "#2196F3",
            "DDoS": "#EF4444"
        },
        text="Records"
    )

    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Comparison")

    selected_feature = st.selectbox(
        "Select a network feature",
        features
    )

    fig = px.box(
        df,
        x="Label",
        y=selected_feature,
        color="Label",
        points=False,
        title=f"{selected_feature} by Traffic Class"
    )

    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)

# ==========================================
# 6. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Machine Learning Model Performance")

    st.markdown(
        "Comparison of Decision Tree and Random Forest classifiers."
    )

    if COMPARISON_PATH.exists():

        comparison = pd.read_csv(COMPARISON_PATH)

        st.subheader("Model Comparison")
        st.dataframe(comparison, use_container_width=True)

        if "Model" in comparison.columns and "Accuracy" in comparison.columns:

            fig = px.bar(
                comparison,
                x="Model",
                y="Accuracy",
                color="Model",
                text="Accuracy",
                title="Model Accuracy Comparison"
            )

            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Model comparison CSV was not found.")

    st.markdown("---")

    st.subheader("Random Forest Confusion Matrix")

    matrix = pd.DataFrame(
        [[19016, 3], [16, 25587]],
        index=["Actual BENIGN", "Actual DDoS"],
        columns=["Predicted BENIGN", "Predicted DDoS"]
    )

    fig = px.imshow(
        matrix,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Random Forest Confusion Matrix"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.metric("Random Forest Accuracy", "99.96%")

# ==========================================
# 7. TRAFFIC PREDICTION
# ==========================================

elif page == "Traffic Prediction":

    st.title("Individual Traffic Prediction")

    st.write(
        "Enter the ten network traffic feature values "
        "to classify a record using the saved Random Forest model."
    )

    st.info(
        "Enter numerical values in the same units and format "
        "as the CICIDS2017 dataset."
    )

    # Use dataset medians as initial example values
    defaults = df[features].median()

    with st.form("prediction_form"):

        st.subheader("Network Traffic Features")

        input_values = {}

        columns = st.columns(2)

        for i, feature in enumerate(features):

            with columns[i % 2]:

                input_values[feature] = st.number_input(
                    feature,
                    value=float(defaults[feature]),
                    format="%.6f"
                )

        submitted = st.form_submit_button(
            "Classify Traffic",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=features
        )

        prediction = model.predict(input_df)[0]

        st.markdown("---")
        st.subheader("Prediction Result")

        if prediction == "BENIGN":

            st.success("BENIGN — Normal Traffic")

        elif prediction == "DDoS":

            st.error("DDoS — Potential DDoS Traffic")

        else:

            st.warning(f"Predicted class: {prediction}")

        st.write("Input features:")
        st.dataframe(input_df, use_container_width=True)

# ==========================================
# 8. FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "Network Traffic Analysis Using Machine Learning | "
    "CICIDS2017 Dataset | Academic Project"
)
