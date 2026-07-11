from flask import Flask, render_template, request
import joblib
import re
import string
from datetime import datetime

app = Flask(__name__)

# Load Model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None
    prediction_time = None

    if request.method == "POST":

        news = request.form["news"]

        cleaned_news = clean_text(news)

        vectorized_news = vectorizer.transform([cleaned_news])

        prediction = model.predict(vectorized_news)[0]

        probability = model.predict_proba(vectorized_news)

        confidence = round(max(probability[0]) * 100, 2)

        prediction_time = datetime.now().strftime("%d %B %Y | %I:%M %p")

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        prediction_time=prediction_time
    )


if __name__ == "__main__":
    app.run(debug=True)