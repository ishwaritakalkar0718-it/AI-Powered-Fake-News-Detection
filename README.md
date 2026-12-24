# 📰 AI Powered Fake News Detection

## 📌 Project Description

The AI Powered Fake News Detection system is a Machine Learning based web application that predicts whether a news article is **Real** or **Fake**.

The project uses **Natural Language Processing (NLP)** and **Machine Learning** techniques to analyze the text entered by the user and classify it using a trained Logistic Regression model.

A simple and interactive web interface is developed using **Streamlit**.

---

## 🎯 Objectives

- Detect fake news using Machine Learning.
- Reduce the spread of misinformation.
- Provide instant prediction for user-entered news articles.
- Demonstrate the practical use of NLP in real-world applications.

---

## 🛠 Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- NLTK
- TF-IDF Vectorization
- Logistic Regression

---

## 📂 Dataset

The project uses two datasets:

- Fake.csv
- True.csv

These datasets contain labelled fake and real news articles used for training the machine learning model.

---

## 🤖 Machine Learning Algorithm

- TF-IDF Vectorization
- Logistic Regression Classifier

---

## 🚀 Features

- User-friendly web interface
- Enter any news article
- Predict whether the news is Real or Fake
- Fast prediction using a trained ML model
- Interactive sidebar with project information

---

## 📁 Project Structure

```
Fake News Detection app
│
├── app.py
├── train_model.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
├── README.md
└── Datasets
    ├── Fake.csv
    └── True.csv
```

---

## ▶️ Installation

### Install dependencies

```
pip install -r requirements.txt
```

### Train the model

```
python train_model.py
```

### Run the application

```
python -m streamlit run app.py
```

---

## 📷 Output

The application predicts whether the entered news article is:

- ✅ REAL NEWS
- ❌ FAKE NEWS

---

## 🔮 Future Scope

- Support multiple languages
- Live news verification using APIs
- Deep Learning models
- Mobile application
- Explainable AI predictions

---

## 👩‍💻 Developer

**Ishwari Takalkar**

IICT Summer Internship 2026

---

## 📜 License

This project is developed for educational and internship purposes.