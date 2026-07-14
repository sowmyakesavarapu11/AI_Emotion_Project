import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
# Reading our training data
data = pd.read_csv("data/emotion_data.csv")
# Sentences
x = data["text"]
# Emotions
y = data["emotion"]
# Convert words into numbers
vector = CountVectorizer()
x_vector = vector.fit_transform(x)
# Creating AI model
model = MultinomialNB()
# Training AI
model.fit(x_vector, y)
# Save trained AI brain
pickle.dump(
    model,
    open("models/model.pkl","wb")
)
# Save word converter
pickle.dump(
    vector,
    open("models/vector.pkl","wb")
)
print("AI Brain Created Successfully")