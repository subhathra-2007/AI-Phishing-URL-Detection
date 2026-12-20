

import streamlit as st
import joblib

st.set_page_config(page_title="AI Phishing URL Detection")

model = joblib.load("phishing_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("AI Phishing URL Detection System")

st.write("Check whether a URL is Safe or Phishing.")

url = st.text_input("Enter a URL:")

if st.button("Check URL"):
    if url:
        features = vectorizer.transform([url])
        prediction = model.predict(features)

        if prediction[0] == 1:
            st.error("Warning! Phishing URL Detected")
        else:
            st.success("This URL appears Safe")
    else:
        st.warning("Please enter a URL.")
