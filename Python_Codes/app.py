import streamlit as st, joblib, re, nltk
from nltk.corpus import stopwords

nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

model = joblib.load("model.pkl")
tfidf = joblib.load("tfidf.pkl")

def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join(w for w in text.split() if w not in stop_words)

st.title("Fake Review Detection")
review = st.text_area("Enter a review:")

if st.button("Check"):
    if review.strip() == "":
        st.warning("Please enter a review.")
    else:
        vec = tfidf.transform([clean(review)])
        result = model.predict(vec)[0]
        if result == 1:
            st.error("FAKE review")
        else:
            st.success("REAL review")