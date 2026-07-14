import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
# Load model
model = load_model(
    "models/bilstm_model.h5"
)
tokenizer = pickle.load(
    open("models/tokenizer.pkl","rb")
)
encoder = pickle.load(
    open("models/encoder.pkl","rb")
)
def bilstm_predict(text):
    sequence = tokenizer.texts_to_sequences(
        [text]
    )
    padded = pad_sequences(
        sequence,
        maxlen=30
    )
    prediction = model.predict(
        padded
    )
    result = prediction.argmax(
        axis=1
    )
    emotion = encoder.inverse_transform(
        result
    )
    return emotion[0]
# testing
if __name__ == "__main__":
    text = input(
        "Enter sentence: "
    )
    print(
        bilstm_predict(text)
    )