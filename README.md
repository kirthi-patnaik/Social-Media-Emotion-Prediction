# 😊 Social Media Emotion Prediction

A Machine Learning project that predicts the dominant emotion of a social media user based on activity statistics.

## Features

- Streamlit Web App
- Random Forest Classifier
- Label Encoding for categorical variables
- Predicts Dominant Emotion

## Technologies

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib

## Dataset Features

- User ID
- Age
- Gender
- Platform
- Daily Usage Time (minutes)
- Posts Per Day
- Likes Received Per Day
- Comments Received Per Day
- Messages Sent Per Day

## Model

Random Forest Classifier

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Project Structure

```
Social-Media-Emotion-Prediction
│
├── app.py
├── emotion_pred.ipynb
├── random_forest_model.pkl
├── gender_encoder.pkl
├── platform_encoder.pkl
├── emotion_encoder.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Author

Kirthi Patnaik