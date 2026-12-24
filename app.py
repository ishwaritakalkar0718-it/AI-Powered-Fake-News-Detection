import streamlit as st
import joblib
import re
import string

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="AI Fake News Detection",
    page_icon="📰",
    layout="wide"
)

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>

.stApp{
background:linear-gradient(to right,#141E30,#243B55);
}

h1,h2,h3,p,label{
color:white;
}

[data-testid="stSidebar"]{
background:#111827;
}

div.stButton > button{
background:#00C853;
color:white;
font-size:18px;
height:55px;
width:100%;
border-radius:12px;
border:none;
font-weight:bold;
}

div.stButton > button:hover{
background:#00E676;
color:black;
}

textarea{
border-radius:15px !important;
}

.result-card{
background:white;
padding:20px;
border-radius:20px;
box-shadow:0px 0px 15px rgba(255,255,255,0.2);
}

.metric-card{
background:#1E293B;
padding:20px;
border-radius:15px;
text-align:center;
color:white;
}

.footer{
text-align:center;
color:white;
font-size:16px;
padding-top:20px;
}

</style>
""",unsafe_allow_html=True)

# -----------------------------
# LOAD MODEL
# -----------------------------
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# -----------------------------
# CLEAN TEXT
# -----------------------------
def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'https?://\S+', '', text)

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)

    text = re.sub(r'\n', ' ', text)

    return text

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.image(
"https://img.icons8.com/color/96/artificial-intelligence.png",
width=90
)

st.sidebar.title("AI Fake News Detector")

st.sidebar.markdown("---")

st.sidebar.success("Machine Learning Project")

st.sidebar.write("### Algorithm")
st.sidebar.write("Logistic Regression")

st.sidebar.write("### Feature Extraction")
st.sidebar.write("TF-IDF")

st.sidebar.write("### Accuracy")
st.sidebar.write("98.72%")

st.sidebar.write("### Dataset")
st.sidebar.write("Fake.csv")
st.sidebar.write("True.csv")

st.sidebar.markdown("---")

st.sidebar.write("### Developer")

st.sidebar.write("Ishwari Takalkar")

st.sidebar.write("IICT Summer Internship")

# -----------------------------
# TITLE
# -----------------------------
st.markdown(
"""
<h1 style='text-align:center;font-size:50px;'>

📰 AI Powered Fake News Detection

</h1>
""",
unsafe_allow_html=True
)

st.markdown(
"""
<p style='text-align:center;font-size:22px;'>

Detect whether the news is REAL or FAKE using Machine Learning

</p>
""",
unsafe_allow_html=True
)

st.write("")

# -----------------------------
# METRICS
# -----------------------------
col1,col2,col3=st.columns(3)

with col1:
    st.metric("Accuracy","98.72%")

with col2:
    st.metric("Algorithm","Logistic")

with col3:
    st.metric("Dataset","Fake + True")

st.write("")

# -----------------------------
# SAMPLE BUTTONS
# -----------------------------
c1,c2=st.columns(2)

with c1:

    if st.button("Load Real News Example"):

        st.session_state.news="""The government announced new healthcare reforms to improve medical facilities across the country."""

with c2:

    if st.button("Load Fake News Example"):

        st.session_state.news="""Aliens landed in Mumbai yesterday and gifted every citizen one million dollars."""

news=st.text_area(

"Enter News Article",

value=st.session_state.get("news",""),

height=250

)
# -----------------------------
# PREDICT BUTTON
# -----------------------------
if st.button("🔍 Predict News"):

    if news.strip() == "":
        st.warning("⚠ Please enter a news article.")
    else:

        cleaned_news = clean_text(news)

        news_vector = vectorizer.transform([cleaned_news])

        prediction = model.predict(news_vector)

        probability = model.predict_proba(news_vector)

        confidence = max(probability[0]) * 100

        st.markdown("---")

        st.subheader("Prediction Result")

        if prediction[0] == 1:

            st.success("🟢 REAL NEWS")

        else:

            st.error("🔴 FAKE NEWS")

        st.progress(int(confidence))

        st.info(f"Confidence Score : {confidence:.2f}%")

# -----------------------------
# ABOUT PROJECT
# -----------------------------
st.markdown("---")

st.header("📖 About Project")

st.write(
"""
This project is developed using **Machine Learning** and
**Natural Language Processing (NLP)** to classify news articles
as **Real** or **Fake**.

The text entered by the user is cleaned, converted into
numerical features using **TF-IDF Vectorization**, and then
classified using a **Logistic Regression** model.
"""
)

# -----------------------------
# PROJECT WORKFLOW
# -----------------------------
st.markdown("---")

st.header("⚙ Project Workflow")

st.markdown("""
```text
User
   │
   ▼
Enter News
   │
   ▼
Text Cleaning
   │
   ▼
TF-IDF Vectorization
   │
   ▼
Logistic Regression
   │
   ▼
Prediction
   │
   ▼
Display REAL or FAKE
""")

# -----------------------------
# FEATURES
# -----------------------------

st.markdown("---")

st.header("✨ Features")

feature1, feature2 = st.columns(2)

with feature1:
    st.success("✔ Machine Learning Based")
    st.success("✔ TF-IDF Feature Extraction")
    st.success("✔ Logistic Regression")
    st.success("✔ Fast Prediction")

with feature2:
    st.success("✔ Clean User Interface")
    st.success("✔ High Accuracy")
    st.success("✔ Easy to Use")
    st.success("✔ Real-time Detection")

# -----------------------------
# ABOUT PROJECT
# -----------------------------

st.markdown("---")

st.header("📌 About this Project")

st.info("""
This AI Powered Fake News Detection System uses **Machine Learning**
to determine whether a news article is **Real** or **Fake**.

The news text is first cleaned and preprocessed.
It is then converted into numerical features using
**TF-IDF Vectorization**.

Finally, a trained **Logistic Regression** model predicts
whether the news is genuine or fake.
""")

# -----------------------------
# DISCLAIMER
# -----------------------------

st.markdown("---")

st.warning("""
⚠ **Disclaimer**

This project is developed for educational and internship purposes.

Predictions are generated using a Machine Learning model and may not always be 100% accurate.
Always verify important news using trusted sources.
""")

# -----------------------------
# FOOTER
# -----------------------------

st.markdown("---")

st.markdown(
"""
<div style='text-align:center;
padding:20px;
border-radius:10px;
background-color:#111827;
color:white;'>

<h3>👨‍💻 Developed by Ishwari Takalkar</h3>

<p>IICT Summer Internship 2026</p>

<p>⭐ AI Powered Fake News Detection ⭐</p>

</div>
""",
unsafe_allow_html=True)