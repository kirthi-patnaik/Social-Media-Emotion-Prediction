import streamlit as st
import pandas as pd
import joblib

# Load model and encoders
model = joblib.load("random_forest_model.pkl")
emotion_encoder = joblib.load("emotion_encoder.pkl")
gender_encoder = joblib.load("gender_encoder.pkl")
platform_encoder = joblib.load("platform_encoder.pkl")

st.set_page_config(page_title="Social Media Emotion Prediction")

st.title("😊 Social Media Emotion Prediction")
st.write("Enter the user details below to predict the emotion.")

user_id = st.number_input("User ID", min_value=1, value=1)

age = st.number_input("Age", min_value=10, max_value=100, value=25)

gender = st.selectbox(
    "Gender",
    gender_encoder.classes_
)

platform = st.selectbox(
    "Platform",
    platform_encoder.classes_
)

daily_usage = st.number_input(
    "Daily Usage Time (minutes)",
    min_value=0,
    max_value=1000,
    value=120
)

posts = st.number_input(
    "Posts Per Day",
    min_value=0,
    max_value=100,
    value=3
)

likes = st.number_input(
    "Likes Received Per Day",
    min_value=0,
    max_value=10000,
    value=50
)

comments = st.number_input(
    "Comments Received Per Day",
    min_value=0,
    max_value=5000,
    value=20
)

messages = st.number_input(
    "Messages Sent Per Day",
    min_value=0,
    max_value=5000,
    value=30
)

if st.button("Predict Emotion"):

    gender_encoded = gender_encoder.transform([gender])[0]
    platform_encoded = platform_encoder.transform([platform])[0]

    input_data = pd.DataFrame({
        "User_ID": [user_id],
        "Age": [age],
        "Gender": [gender_encoded],
        "Platform": [platform_encoded],
        "Daily_Usage_Time (minutes)": [daily_usage],
        "Posts_Per_Day": [posts],
        "Likes_Received_Per_Day": [likes],
        "Comments_Received_Per_Day": [comments],
        "Messages_Sent_Per_Day": [messages]
    })

    prediction = model.predict(input_data)

    emotion = emotion_encoder.inverse_transform(prediction)

    st.success(f"Predicted Emotion: {emotion[0]}")