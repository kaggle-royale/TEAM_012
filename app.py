import streamlit as st
import joblib
import pandas as pd
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import io

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="⭐ Review Star Predictor",
    page_icon="⭐",
    layout="centered"
)

st.title("⭐ Review Star Predictor (TF-IDF + LinearSVC)")
st.write("Predict Amazon review stars from text. You can either input text or upload a CSV file with reviews.")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

# ---------------- SINGLE TEXT PREDICTION ----------------
st.subheader("Single Review Prediction")
review_text = st.text_area(
    "Enter your review:",
    height=150,
    placeholder="The product quality is excellent and delivery was fast..."
)
predict_btn = st.button("Predict ⭐")

if predict_btn:
    if review_text.strip() == "":
        st.warning("Please enter review text.")
    else:
        vec = vectorizer.transform([review_text])
        prediction = model.predict(vec)[0]
        st.success(f"⭐ Predicted Rating: **{prediction} Stars**")

        # Friendly label
        if prediction <= 2:
            st.error("Sentiment: Negative 😞")
        elif prediction == 3:
            st.warning("Sentiment: Neutral 😐")
        else:
            st.success("Sentiment: Positive 😊")

# ---------------- CSV FILE PREDICTION ----------------
st.subheader("Batch Prediction (CSV Upload)")
st.write("Upload a CSV with a column named 'text' containing reviews.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        if 'text' not in df.columns:
            st.error("CSV must contain a 'text' column!")
        else:
            st.info(f"Predicting {len(df)} reviews...")

            X_vec = vectorizer.transform(df['text'].astype(str))
            df['predicted_star'] = model.predict(X_vec)

            st.success("Prediction Complete ✅")
            st.dataframe(df.head(10))

            # CSV download
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="Download Predictions as CSV",
                data=csv_buffer.getvalue(),
                file_name="predicted_reviews.csv",
                mime="text/csv"
            )
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
