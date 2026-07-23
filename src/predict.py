import os
import joblib
from src.preprocess import clean_text

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
VEC_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")

def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VEC_PATH):
        raise FileNotFoundError(
            "Model or vectorizer not found. Please run 'python main.py train' first."
        )
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)
    return model, vectorizer

def predict_message(message):
    """
    Predicts whether a single message is Spam or Ham.
    """
    model, vectorizer = load_artifacts()
    
    # Preprocess the message
    cleaned = clean_text(message)
    
    # Vectorize
    vec_msg = vectorizer.transform([cleaned])
    
    # Predict
    prediction = model.predict(vec_msg)[0]
    
    return "Spam" if prediction == 1 else "Ham"

def predict_batch(messages):
    """
    Predicts a list of messages.
    """
    model, vectorizer = load_artifacts()
    
    cleaned_msgs = [clean_text(m) for m in messages]
    vec_msgs = vectorizer.transform(cleaned_msgs)
    predictions = model.predict(vec_msgs)
    
    return ["Spam" if p == 1 else "Ham" for p in predictions]
