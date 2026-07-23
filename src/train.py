import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

from src.data_loader import load_data
from src.preprocess import preprocess_dataframe

MODELS_DIR = "models"

def train_and_evaluate(df):
    """
    Trains Naive Bayes and SVM models and evaluates their performance.
    Saves the best model and the vectorizer.
    """
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)

    X = df['clean_message']
    y = df['label_num']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Feature extraction (TF-IDF)
    print("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train Naive Bayes
    print("\n--- Training Naive Bayes (MultinomialNB) ---")
    nb_model = MultinomialNB()
    nb_model.fit(X_train_vec, y_train)
    nb_preds = nb_model.predict(X_test_vec)
    nb_acc = accuracy_score(y_test, nb_preds)
    print(f"Naive Bayes Accuracy: {nb_acc:.4f}")
    print(classification_report(y_test, nb_preds, target_names=['Ham', 'Spam']))

    # Train SVM
    print("\n--- Training Support Vector Machine (LinearSVC) ---")
    svm_model = LinearSVC(random_state=42, dual=False)
    svm_model.fit(X_train_vec, y_train)
    svm_preds = svm_model.predict(X_test_vec)
    svm_acc = accuracy_score(y_test, svm_preds)
    print(f"SVM Accuracy: {svm_acc:.4f}")
    print(classification_report(y_test, svm_preds, target_names=['Ham', 'Spam']))

    # Select the best model and save
    best_model = nb_model if nb_acc > svm_acc else svm_model
    best_model_name = "Naive Bayes" if nb_acc > svm_acc else "SVM"
    print(f"\nBest model is {best_model_name}. Saving models...")

    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
    
    print(f"Models saved in {MODELS_DIR}/")

def main():
    print("Loading data...")
    df = load_data()
    
    df = preprocess_dataframe(df)
    
    # Drop any NaNs that might have appeared during preprocessing
    df = df.dropna(subset=['clean_message', 'label_num'])
    
    train_and_evaluate(df)

if __name__ == "__main__":
    main()
