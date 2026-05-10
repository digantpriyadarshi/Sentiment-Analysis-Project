import streamlit as st
import joblib
import re
import nltk
import pandas as pd

from nltk.corpus import stopwords

# Download stopwords
nltk.download('stopwords')

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title='Sentiment Analysis',
    layout='wide'
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.main {
    background: linear-gradient(to right, #0f172a, #111827);
}

.title {
    font-size: 60px;
    font-weight: bold;
    color: white;
    text-align: center;
    margin-top: 10px;
}

.subtitle {
    text-align: center;
    font-size: 22px;
    color: #cbd5e1;
    margin-bottom: 40px;
}

.stTextArea textarea {
    background-color: #1e293b !important;
    color: white !important;
    border-radius: 18px !important;
    border: 2px solid #3b82f6 !important;
    font-size: 18px !important;
}

.stButton button {
    width: 100%;
    background: linear-gradient(to right, #2563eb, #7c3aed);
    color: white;
    font-size: 20px;
    font-weight: bold;
    border-radius: 15px;
    height: 3.5em;
    border: none;
}

.stButton button:hover {
    background: linear-gradient(to right, #1d4ed8, #6d28d9);
    color: white;
}

.result-box {
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    font-size: 30px;
    font-weight: bold;
    margin-top: 25px;
}

.metric-box {
    background-color: #1e293b;
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    color: white;
    box-shadow: 0px 5px 15px rgba(0,0,0,0.4);
}

.footer {
    text-align: center;
    color: #94a3b8;
    margin-top: 40px;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================

model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# =========================
# STOPWORDS
# =========================

stop_words = set(stopwords.words('english'))

# =========================
# CLEANING FUNCTION
# =========================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'http\\S+', '', text)

    text = re.sub(r'[^a-zA-Z ]', '', text)

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return ' '.join(words)

# =========================
# HEADER GRAPHIC
# =========================

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.progress(40)

with col2:
    st.progress(65)

with col3:
    st.progress(90)

with col4:
    st.progress(55)

with col5:
    st.progress(100)

st.markdown("<br>", unsafe_allow_html=True)

# =========================
# TITLE
# =========================

st.markdown(
    '<div class="title">Sentiment Analysis Using Machine Learning</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Analyze Reviews and Detect Human Emotions Using Artificial Intelligence</div>',
    unsafe_allow_html=True
)

# =========================
# LAYOUT
# =========================

left_col, right_col = st.columns([2, 1])

# =========================
# LEFT COLUMN
# =========================

with left_col:

    user_input = st.text_area(
        'Enter your review below:',
        height=250,
        placeholder='Type your movie review, product feedback, or comment here...'
    )

    analyze = st.button('Analyze Sentiment')

# =========================
# RIGHT COLUMN
# =========================

with right_col:

    st.markdown(
        """
        <div class='metric-box'>
            <h2>Model Information</h2>
            <hr>
            <p><b>Algorithm</b><br>Logistic Regression</p>
            <p><b>Vectorizer</b><br>TF-IDF</p>
            <p><b>Dataset</b><br>IMDB Reviews</p>
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================
# PREDICTION
# =========================

if analyze:

    if user_input.strip() == '':

        st.warning('Please enter some text.')

    else:

        cleaned = clean_text(user_input)

        vectorized = vectorizer.transform([cleaned])

        prediction = model.predict(vectorized)[0]

        probabilities = model.predict_proba(vectorized)

        confidence = max(probabilities[0]) * 100

        # POSITIVE RESULT
        if prediction == 'positive':

            st.markdown(
                f'''
                <div class="result-box" style="background:linear-gradient(to right,#14532d,#166534);color:white;">
                    <div style="font-size:80px;">📈</div>
                    POSITIVE SENTIMENT
                    <br><br>
                    Confidence Score: {confidence:.2f}%
                </div>
                ''',
                unsafe_allow_html=True
            )

        # NEGATIVE RESULT
        else:

            st.markdown(
                f'''
                <div class="result-box" style="background:linear-gradient(to right,#7f1d1d,#991b1b);color:white;">
                    <div style="font-size:80px;">📉</div>
                    NEGATIVE SENTIMENT
                    <br><br>
                    Confidence Score: {confidence:.2f}%
                </div>
                ''',
                unsafe_allow_html=True
            )

        # =========================
        # CHART
        # =========================

        st.subheader('Prediction Probability')

        chart_data = pd.DataFrame({
            'Sentiment': model.classes_,
            'Probability': probabilities[0]
        })

        st.bar_chart(chart_data.set_index('Sentiment'))

# =========================
# SIDEBAR
# =========================

st.sidebar.image(
    "https://cdn-icons-png.flaticon.com/512/4149/4149680.png",
    width=180
)

st.sidebar.title("Project Overview")

st.sidebar.write("""
This project performs:
- NLP preprocessing
- Sentiment prediction
- Text classification
- Machine Learning analysis
""")

st.sidebar.write("---")

st.sidebar.subheader("Sample Inputs")

st.sidebar.info("This movie was absolutely fantastic")

st.sidebar.info("Worst product I have ever used")

# =========================
# FOOTER
# =========================

st.markdown(
    """
    <div class="footer">
        AI Powered Sentiment Analysis Dashboard
    </div>
    """,
    unsafe_allow_html=True
)
