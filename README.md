# Fake_News_detection
Fake-News-Detection is a Machine Learning and NLP-based web application that classifies news articles as REAL or FAKE using TF-IDF Vectorization and Logistic Regression. Built with Python, Flask, Scikit-learn, HTML, and CSS.
# 📰 Fake-News-Detection

A Machine Learning and Natural Language Processing (NLP) based web application that detects whether a news article is **REAL** or **FAKE**. The project uses **TF-IDF Vectorization** and **Logistic Regression** to classify news articles through a simple Flask web interface.

---

## 📌 Features

- 🔍 Detects whether news is REAL or FAKE
- 🤖 Machine Learning-based prediction
- 📝 Natural Language Processing (NLP)
- 📊 TF-IDF Vectorization
- 🧠 Logistic Regression Classifier
- 🌐 Flask Web Application
- 💻 User-friendly Interface
- 🇮🇳 Custom Indian News Dataset

---

## 🛠️ Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Joblib
- HTML5
- CSS3

---

## 📂 Project Structure

```
Fake-News-Detection/
│
├── app.py
├── train_model.py
├── model.pkl
├── vectorizer.pkl
├── indian_fake_news_dataset.csv
├── templates/
│   └── index.html
├── static/
│   └── style.css
└── README.md
```

---

## ⚙️ Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/Fake-News-Detection.git
```

### 2️⃣ Navigate to the Project Folder

```bash
cd Fake-News-Detection
```

### 3️⃣ Install Required Libraries

```bash
pip install pandas numpy scikit-learn flask joblib nltk
```

---

## ▶️ Train the Model

Run:

```bash
python train_model.py
```

This will generate:

- `model.pkl`
- `vectorizer.pkl`

---

## 🚀 Run the Application

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## 📷 Application Workflow

1. Enter a news article.
2. Click **Analyze News**.
3. The model processes the text using NLP.
4. The trained model predicts whether the news is **REAL** or **FAKE**.
5. The result is displayed on the web page.

---

## 🧠 Machine Learning Workflow

- Data Collection
- Data Preprocessing
- Text Cleaning
- TF-IDF Vectorization
- Train-Test Split
- Logistic Regression Model Training
- Model Evaluation
- Model Deployment using Flask

---

## 📈 Future Enhancements

- Increase dataset size for better accuracy
- Compare multiple Machine Learning models (Naive Bayes, SVM)
- Display prediction confidence score
- Store prediction history
- Generate PDF reports
- Deploy the application online

---

## 👩‍💻 Author

**Uttaman Sai Charishma**

B.Sc. Data Science  
Aditya Women's Degree College, Gajuwaka  
Visakhapatnam, Andhra Pradesh

---

⭐ If you found this project helpful, consider giving it a **Star** on GitHub!
