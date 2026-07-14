import pandas as pd
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense
from sklearn.preprocessing import LabelEncoder
# Load data
data = pd.read_csv(
    "data/emotion_data.csv"
)
texts = data["text"]
labels = data["emotion"]
# Convert emotions into numbers
encoder = LabelEncoder()
y = encoder.fit_transform(labels)
# Convert words into numbers
tokenizer = Tokenizer(
    num_words=5000
)
tokenizer.fit_on_texts(texts)
x = tokenizer.texts_to_sequences(texts)
x = pad_sequences(
    x,
    maxlen=30
)
# Create BiLSTM model
model = Sequential()
model.add(
    Embedding(
        5000,
        64
    )
)
model.add(
    Bidirectional(
        LSTM(64)
    )
)
model.add(
    Dense(
        32,
        activation="relu"
    )
)
model.add(
    Dense(
        5,
        activation="softmax"
    )
)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
# Train model
model.fit(
    x,
    y,
    epochs=20
)
# Save model
model.save(
    "models/bilstm_model.h5"
)
pickle.dump(
    tokenizer,
    open("models/tokenizer.pkl","wb")
)
pickle.dump(
    encoder,
    open("models/encoder.pkl","wb")
)
print("BiLSTM Model Created Successfully")