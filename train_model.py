# ============================================
# FAKE NEWS DETECTION PROJECT
# STEP 2 - TRAINING THE MODEL
# ============================================

# Import Libraries
import pandas as pd
import re
import string
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --------------------------------------------
# Load Dataset
# --------------------------------------------

data = pd.read_csv("indian_fake_news_dataset.csv")
data = data.dropna()

# --------------------------------------------
# Text Cleaning Function
# --------------------------------------------

def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Clean Text
data["Text"] = data["Text"].apply(clean_text)

# Combine Title + Text
data["News"] = data["Title"] + " " + data["Text"]

# --------------------------------------------
# Features and Labels
# --------------------------------------------

X = data["News"]
y = data["Label"]

# --------------------------------------------
# Split Dataset
# --------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# --------------------------------------------
# TF-IDF Vectorization
# --------------------------------------------

vectorizer = TfidfVectorizer(stop_words="english")

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# --------------------------------------------
# Train Logistic Regression Model
# --------------------------------------------

model = LogisticRegression()

model.fit(X_train_tfidf, y_train)

# --------------------------------------------
# Predictions
# --------------------------------------------

y_pred = model.predict(X_test_tfidf)

# --------------------------------------------
# Accuracy
# --------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\n===================================")
print("MODEL ACCURACY")
print("===================================")

print(f"Accuracy : {accuracy * 100:.2f}%")

print("\n===================================")
print("CLASSIFICATION REPORT")
print("===================================")

print(classification_report(y_test, y_pred))

print("\n===================================")
print("CONFUSION MATRIX")
print("===================================")

print(confusion_matrix(y_test, y_pred))

# --------------------------------------------
# Save Model
# --------------------------------------------

joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\n===================================")
print("Model saved as model.pkl")
print("Vectorizer saved as vectorizer.pkl")
print("===================================")