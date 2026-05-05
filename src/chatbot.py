import json
import pickle
import random
import os
from entities import extract_entities

# -----------------------
# Load model + vectorizer
# -----------------------
base_dir = os.path.dirname(os.path.dirname(__file__))

model = pickle.load(open(os.path.join(base_dir, "model.pkl"), "rb"))
vectorizer = pickle.load(open(os.path.join(base_dir, "vectorizer.pkl"), "rb"))

# -----------------------
# Load intents
# -----------------------
with open(os.path.join(base_dir, "data", "intents.json"), encoding="utf-8") as file:
    data = json.load(file)

# -----------------------
# Helper: get response
# -----------------------
def get_response(intent_tag):
    for intent in data["intents"]:
        if intent["tag"] == intent_tag:
            return random.choice(intent["responses"])
    return "I didn't understand that."

# -----------------------
# Predict intent
# -----------------------
def predict_intent(text):
    X = vectorizer.transform([text])
    return model.predict(X)[0]

# -----------------------
# Smart response engine
# -----------------------
def generate_response(intent, entities):
    base_response = get_response(intent)

    cities = entities.get("GPE", [])
    persons = entities.get("PERSON", [])
    dates = entities.get("DATE", [])

    # -------- WEATHER LOGIC --------
    if intent == "weather":
        if cities:
            return f"🌤 Checking weather for {cities[0]}..."
        return "🌍 Tell me your city so I can check weather."

    # -------- BOOK TRIP LOGIC --------
    if intent == "book_trip":
        if cities:
            return f"✈️ Great! Booking your trip to {cities[0]}..."
        return "🧳 Where do you want to travel?"

    # -------- GREETING --------
    if intent == "greeting":
        if persons:
            return f"👋 Hello {persons[0]}! How can I help you?"
        return "👋 Hello! How can I help you?"

    # -------- GOODBYE --------
    if intent == "goodbye":
        return "👋 Goodbye! Take care."

    # -------- DEFAULT (fallback) --------
    return base_response

# -----------------------
# Chat loop
# -----------------------
print("🤖 Chatbot is running! Type 'exit' to stop.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Bot: Goodbye!")
        break

    # ML prediction
    intent = predict_intent(user_input)

    # NLP entity extraction
    entities = extract_entities(user_input)

    # Smart response generation
    response = generate_response(intent, entities)

    print("Bot:", response)
    print("Entities:", entities)