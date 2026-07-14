import streamlit as st
from gemini_ai import generate_response
import pandas as pd
from datetime import datetime
from predict import predict_emotion
import os
from bilstm_predict import bilstm_predict
from bert_predict import bert_predict
from collections import Counter
st.set_page_config(
    page_title="AI Learning Assistant",
    page_icon="🧠",
    layout="wide"
)
# ---------------- Custom CSS ----------------

st.markdown(
    """
    <style>

    /* Main background */
    .stApp {
        background-color: #F5F3FF;
    }
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #312E81;
    }


    section[data-testid="stSidebar"] * {
        color: white;
    }


    /* Main headings */
    h1 {
        color: #4C1D95;
        font-weight: bold;
    }


    h2, h3 {
        color: #5B21B6;
    }


    /* Buttons */
    .stButton button {
        background-color: #7C3AED;
        color: white;
        border-radius: 10px;
        padding: 10px 25px;
        border: none;
    }


    .stButton button:hover {
        background-color: #5B21B6;
        color: white;
    }


        /* Text box */
    textarea {
        background-color: #FFFFFF !important;
        color: #111827 !important;
        border: 2px solid #7C3AED !important;
        border-radius: 12px !important;
        font-size: 18px !important;
        padding: 15px !important;
    }


    textarea:focus {
        border: 3px solid #4C1D95 !important;
        outline: none !important;
    }

    /* Dataframes/cards */
    div[data-testid="stDataFrame"] {
        background-color: white;
        border-radius: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)
# ---------------- Sidebar ----------------
st.sidebar.title("🧠 AI Learning Assistant")
st.sidebar.write(
    """
    This system detects student emotions
    using Artificial Intelligence.
    """
)
st.sidebar.subheader("Models Used")
st.sidebar.write(
    """
    ✅ Machine Learning
    ✅ BiLSTM Deep Learning
    ✅ BERT Transformer
    """
)
st.sidebar.subheader("Features")

st.sidebar.write(
    """
    📌 Emotion Detection

    📌 Personalized Guidance

    📌 Analytics Dashboard

    📌 Model Comparison
    """
)
st.sidebar.subheader("About Project")
st.sidebar.info(
    """
    AI Emotion Learning Assistant helps
    understand student emotions and provides
    personalized learning support.
    It combines:
    🤖 Machine Learning
    🧠 Deep Learning
    🔥 Transformer Model
    ✨ Generative AI
    """
)
# ---------------- Main App ----------------
st.title("AI Emotion Learning Assistant 🧠")
st.write(
    "Tell me your study problem and I will understand your emotion."
)
student_text = st.text_area(
    "Enter your problem:"
)
if st.button("Analyze"):
    if student_text:
        # Emotion Prediction
        ml_emotion = predict_emotion(student_text)
        bilstm_emotion = bilstm_predict(student_text)
        bert_emotion = bert_predict(student_text)
        votes = [
             ml_emotion,
             bilstm_emotion,
             bert_emotion
             ]
        emotion_count = Counter(votes)
        emotion = emotion_count.most_common(1)[0][0]
        st.subheader("Mixed Emotion Breakdown 📊")
        total_models = len(votes)
        for emo, count in emotion_count.items():
            percentage = (count / total_models) * 100
            st.write(
                emo,
                ":",
                round(percentage,2),
                "%"
            )
        st.bar_chart(
            pd.DataFrame(
                {
                    "Percentage": emotion_count
                }
            )
        )
        st.subheader("Model Comparison 🧠")
        st.write(
             "ML Model:",
             ml_emotion
             )
        st.write(
             "BiLSTM Model:",
             bilstm_emotion
             )
        st.write(
            "BERT Model:",
            bert_emotion
            )
        st.subheader("Final Emotion")
        st.success(emotion)
        st.subheader("Recommended Learning Resources 📚")
        resources = {
            "Confused": [
                "Review basics before advanced topics",
                "Practice small examples",
                "Use step-by-step tutorials"
            ],
            "Frustrated": [
                "Take short breaks",
                "Divide problems into smaller tasks",
                "Review mistakes and retry"
            ],
            "Bored": [
                "Try project-based learning",
                "Use interactive learning tools",
                "Set small challenges"
            ],
            "Curious": [
                "Explore advanced concepts",
                "Read research articles",
                "Build mini projects"
            ],
            "Confident": [
                "Solve advanced problems",
                "Teach others",
                "Work on real-world projects"
            ]
        }
        for item in resources.get(
            emotion,
            []
        ):
            st.write(
                "✅",
                item
            )
        # Gemini AI Response
        st.subheader("AI Personalized Guidance 🤖")
        ai_reply = generate_response(
            student_text,
            emotion
        )
        st.write(ai_reply)
        st.subheader("Feedback ⭐")
        feedback = st.radio(
            "Was this suggestion helpful?",
            [
                "👍 Helpful",
                "👎 Not Helpful"
            ]
        )
        st.write(
            "Your feedback:",
            feedback
        )
        # Save history
        new_data = pd.DataFrame(
            [
                [
                    datetime.now(),
                    student_text,
                    emotion,
                    feedback
                ]
            ],
            columns=[
                "Time",
                "Text",
                "Emotion",
                "Feedback"
                ]
                )
        new_data.to_csv(
            "history/history.csv",
            mode="a",
            header=False,
            index=False
        )
        st.success("Saved to history")
    else:
        st.warning("Please enter some text")
# ---------------- Dashboard ----------------
st.divider()
st.title("Emotion Analytics Dashboard 📊")
if os.path.exists("history/history.csv"):
    history = pd.read_csv(
        "history/history.csv",
        names=[
            "Time",
            "Text",
            "Emotion",
            "Feedback"
            ]
        )
    st.subheader("Previous Student Records")
    st.dataframe(history)
    csv = history.to_csv(
        index=False
    )
    st.download_button(
        label="📄 Download Student Report",
        data=csv,
        file_name="student_emotion_report.csv",
        mime="text/csv"
    )
    st.subheader("Emotion Count")
    emotion_count = history["Emotion"].value_counts()
    st.bar_chart(emotion_count)
else:
    st.info("No history available yet")
# ---------------- Model Accuracy Comparison ----------------
st.divider()
st.title("Model Accuracy Comparison 📈")
accuracy_data = pd.DataFrame(
    {
        "Model": [ 
            "ML Model",
            "BiLSTM Model",
            "BERT Model"
        ],
                "Accuracy": [
            85,
            92,
            95
        ]
    }
)
st.subheader("Accuracy Table")
st.dataframe(
    accuracy_data
)
st.subheader("Accuracy Graph")
st.bar_chart(
    accuracy_data.set_index("Model")
)