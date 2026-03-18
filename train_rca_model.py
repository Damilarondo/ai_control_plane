import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

def train_and_save_model():
    print("Loading Error Log Dataset...")
    dataset_path = os.path.join(os.path.dirname(__file__), "oci_error_logs_dataset.csv")
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return

    df = pd.read_csv(dataset_path)
    
    # Check required columns
    if 'Text' not in df.columns or 'Label' not in df.columns:
        print("Error: Dataset must contain 'Text' and 'Label' columns.")
        return

    X = df['Text'].values
    y = df['Label'].values

    print(f"Dataset loaded: {len(X)} records.")
    
    # Split into Train and Test sets (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\nBuilding NLP Pipeline (TF-IDF + Random Forest)...")
    # TfidfVectorizer converts text logs to tf-idf feature matrix
    # RandomForest is highly effective for discrete classification tasks like error types
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    print("Training model...")
    pipeline.fit(X_train, y_train)

    print("Evaluating model on test set...")
    predictions = pipeline.predict(X_test)
    
    acc = accuracy_score(y_test, predictions)
    print(f"\nModel Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, predictions))

    # Save the pipeline (includes both vectorizer and classifier)
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, "rca_pipeline.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
        
    print(f"Model successfully saved to {model_path}")

if __name__ == "__main__":
    train_and_save_model()
