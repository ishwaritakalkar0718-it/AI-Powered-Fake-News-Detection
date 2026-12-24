import pandas as pd
import re
import string
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("Loading Dataset...")

fake = pd.read_csv("Datasets/Fake.csv")
true = pd.read_csv("Datasets/True.csv")

fake["label"] = 0
true["label"] = 1

data = pd.concat([fake, true], ignore_index=True)

data = data[["text", "label"]]

print("Dataset Loaded Successfully!")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    return text

print("Cleaning Data...")

data["text"] = data["text"].apply(clean_text)

print("Vectorizing Text...")

# Reduced vocabulary to reduce model size
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=300,
    min_df=2,
    max_df=0.95
)

X = vectorizer.fit_transform(data["text"])
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Logistic Regression...\n")

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("Accuracy :", round(accuracy * 100, 2), "%")

print("\nSaving Model...")

joblib.dump(model, "model.pkl", compress=9)
joblib.dump(vectorizer, "vectorizer.pkl", compress=9)

print("Model Saved Successfully!")
print("Final Accuracy :", round(accuracy * 100, 2), "%")