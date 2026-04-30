import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("train.txt", sep=";", header=None)
data.columns = ["text", "emotion"]

# Train model
X = data["text"]
y = data["emotion"]

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english'
)

X_vec = vectorizer.fit_transform(X)

model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_vec, y)

# UI
st.title("💬 Emotion Analyzer")

st.write("Enter a sentence and detect its emotion")

user_input = st.text_input("Type your text here:")

if st.button("Predict"):
    if user_input:
        input_vec = vectorizer.transform([user_input])
        prediction = model.predict(input_vec)[0]
        st.success(f"Predicted Emotion: {prediction}")
    else:
        st.warning("Please enter some text")