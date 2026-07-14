from transformers import pipeline
classifier = pipeline(
    "text-classification",
    model="bhadresh-savani/distilbert-base-uncased-emotion"
)

def bert_predict(text):
    result = classifier(text)
    emotion = result[0]["label"]
    mapping = {
        "sadness": "Confused",
        "anger": "Frustrated",
        "joy": "Confident",
        "surprise": "Curious",
        "love": "Confident",
        "fear": "Confused"
    }
    final_emotion = mapping.get(
        emotion.lower(),
        "Confused"
    )
    return final_emotion
if __name__ == "__main__":
    text = input("Enter text: ")
    print(
        bert_predict(text)
    )