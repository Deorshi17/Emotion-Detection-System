import os
import sys

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure resources are available
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_and_lemmatize(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)        # remove URLs
    text = re.sub(r"@\w+", "", text)           # remove mentions
    text = re.sub(r"#\w+", "", text)           # remove hashtags
    text = re.sub(r"[^a-z\s]", "", text)       # keep only letters
    
    # Lemmatization and stopword removal
    words = [lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words]
    return " ".join(words).strip()

def test_model():
    print("Loading models...")
    # These paths are relative to the project root, so we should run from there or use absolute paths.
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    vectorizer_path = os.path.join(base_dir, 'Models', 'tfidf_vectorizer.pkl')
    model_path = os.path.join(base_dir, 'Models', 'best_sentiment_model.pkl')
    
    try:
        vectorizer = joblib.load(vectorizer_path)
        model = joblib.load(model_path)
        print("Models loaded successfully!")
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    test_sentences = [
        "I am having a wonderful day! The weather is perfect.", # Positive
        "This is the worst experience of my life, I am so angry.", # Negative
        "The train leaves at 5 PM tomorrow.", # Neutral
        "I'm feeling so sad and heartbroken about the news.", # Negative
        "I absolutely love this new phone, it's fantastic!" # Positive
    ]

    print("\n--- Testing Model Predictions ---")
    for sentence in test_sentences:
        print(f"\nOriginal Text: '{sentence}'")
        
        # Without preprocessing (the old bug)
        vectorized_raw = vectorizer.transform([sentence])
        pred_raw = model.predict(vectorized_raw)[0]
        
        # With preprocessing (the fix)
        cleaned_text = clean_and_lemmatize(sentence)
        vectorized_clean = vectorizer.transform([cleaned_text])
        pred_clean = model.predict(vectorized_clean)[0]
        
        print(f"Cleaned Text: '{cleaned_text}'")
        print(f"Prediction WITHOUT preprocessing: {pred_raw}")
        print(f"Prediction WITH preprocessing: {pred_clean}")

if __name__ == "__main__":
    test_model()
