
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

# Page configuration
st.set_page_config(
    page_title="Online Transaction Fraud Detection",
    page_icon="🏦",
    layout="wide"
)

# Load trained model and preprocessor
@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load("preprocessor.pkl")
    model = tf.keras.models.load_model("model.keras")
    return preprocessor, model


st.title("🏦 Online Transaction Fraud Detection")

st.write(
    "Upload transaction data to identify potentially fraudulent "
    "and genuine transactions using our trained ANN model."
)

st.info("Classification threshold: 0.7")

# Load model files
try:
    preprocessor, model = load_artifacts()
    st.success("Model and preprocessor loaded successfully!")

except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()


# Upload CSV file
st.subheader("Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset Preview")
        st.dataframe(data.head())

        st.write("Dataset Shape:", data.shape)

        if st.button("Detect Fraud"):

            with st.spinner("Analysing transactions..."):

                input_data = data.copy()

                # Remove target column if present
                if "isFraud" in input_data.columns:
                    input_data = input_data.drop(
                        columns=["isFraud"]
                    )

                # Create TransactionDay feature
                if "TransactionDT" in input_data.columns:
                    input_data["TransactionDay"] = (
                        input_data["TransactionDT"] // (24 * 60 * 60)
                    ).astype(int)

                # Match training feature columns
                required_columns = list(
                    preprocessor.feature_names_in_
                )

                missing_columns = [
                    col for col in required_columns
                    if col not in input_data.columns
                ]

                if missing_columns:
                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing_columns)
                    )
                    st.stop()

                input_data = input_data[required_columns]

                # Apply saved preprocessing
                processed_data = preprocessor.transform(input_data)

                # Predict in batches
                probabilities = []
                batch_size = 1024

                progress = st.progress(0)

                total_batches = (
                    (processed_data.shape[0] + batch_size - 1)
                    // batch_size
                )

                for batch_number, start in enumerate(
                    range(0, processed_data.shape[0], batch_size)
                ):

                    batch = processed_data[
                        start:start + batch_size
                    ]

                    if hasattr(batch, "toarray"):
                        batch = batch.toarray()

                    batch = np.asarray(
                        batch,
                        dtype=np.float32
                    )

                    batch_probabilities = model.predict(
                        batch,
                        verbose=0
                    ).ravel()

                    probabilities.extend(batch_probabilities)

                    progress.progress(
                        (batch_number + 1) / total_batches
                    )

                probabilities = np.array(probabilities)

                # Apply selected threshold
                predictions = (
                    probabilities >= 0.7
                ).astype(int)

                # Prepare results
                results = data.copy()

                results["Fraud_Probability"] = probabilities

                results["Prediction"] = np.where(
                    predictions == 1,
                    "Fraud",
                    "Genuine"
                )

                st.success("Transaction analysis completed!")

                # Display summary
                total = len(results)

                fraud_count = int(
                    (predictions == 1).sum()
                )

                genuine_count = total - fraud_count

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Transactions",
                    total
                )

                col2.metric(
                    "Fraud Transactions",
                    fraud_count
                )

                col3.metric(
                    "Genuine Transactions",
                    genuine_count
                )

                # Display predictions
                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                # Download results
                csv = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Prediction Results",
                    data=csv,
                    file_name="fraud_detection_results.csv",
                    mime="text/csv"
                )

    except Exception as e:
        st.error(f"Error processing the uploaded file: {e}")


st.divider()

st.caption(
    "Online Transaction Fraud Detection using Artificial Neural Networks (ANN)."
)
