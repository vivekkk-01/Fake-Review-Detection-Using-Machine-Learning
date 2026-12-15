import pandas as pd, re, joblib, nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

# 1. DATASET
df = pd.read_csv("C:\\Users\\Admin\\Downloads\\fake_review_detection\\dataset\\fake reviews dataset.csv")
TEXT_COL, LABEL_COL = "text_", "label"   # change if yours differ

# 2. DATA PREPROCESSING
df = df[[TEXT_COL, LABEL_COL]].dropna().drop_duplicates()
# Map labels to FAKE=1 / REAL=0 (CG = computer generated = fake)
df[LABEL_COL] = df[LABEL_COL].map({"CG": 1, "OR": 0})
df = df.dropna()

# 3. TEXT CLEANING
def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

df["clean"] = df[TEXT_COL].apply(clean)

# 4. TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df["clean"])
y = df[LABEL_COL]

# 5. TRAIN
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 6. TEST
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# 7. SAVE
joblib.dump(model, "model.pkl")
joblib.dump(tfidf, "tfidf.pkl")
print("Saved model.pkl and tfidf.pkl")

