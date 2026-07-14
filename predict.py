import pickle
# Load AI brain
model = pickle.load(
    open("models/model.pkl", "rb")
)
# Load word converter
vector = pickle.load(
    open("models/vector.pkl", "rb")
)
def predict_emotion(text):
    # Convert sentence into numbers
    data = vector.transform([text])
    # Predict emotion
    emotion = model.predict(data)
    return emotion[0]
# Testing
if __name__ == "__main__":
    user_text = input("Enter your problem: ")
    result = predict_emotion(user_text)
    print("Detected Emotion:", result)