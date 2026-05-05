import json
import numpy as np
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -----------------------
# Load dataset safely
# -----------------------
base_dir = os.path.dirname(os.path.dirname(__file__))
data_path = os.path.join(base_dir, "data", "intents.json")

with open(data_path, "r", encoding="utf-8") as file:
    data = json.load(file)

texts = []
labels = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        texts.append(pattern)
        labels.append(intent["tag"])

# -----------------------
# Vectorization
# -----------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

# -----------------------
# Model training
# -----------------------
model = LogisticRegression(max_iter=1000)
model.fit(X, labels)

# -----------------------
# SAFE SAVE (IMPORTANT FIX)
# -----------------------
model_path = os.path.join(base_dir, "model.pkl")
vectorizer_path = os.path.join(base_dir, "vectorizer.pkl")

with open(model_path, "wb") as f:
    pickle.dump(model, f)

with open(vectorizer_path, "wb") as f:
    pickle.dump(vectorizer, f)

print("Model + Vectorizer saved successfully!")