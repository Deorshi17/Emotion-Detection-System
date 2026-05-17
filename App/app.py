import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Set page config
st.set_page_config(page_title="Sentiment Analysis App", page_icon="🎭")

@st.cache_resource
def load_nltk_resources():
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True) # Sometimes required for wordnet in newer NLTK versions
    
    sw = set(stopwords.words('english'))
    lem = WordNetLemmatizer()
    # Dummy call to force NLTK to load the corpus into memory and avoid race conditions
    lem.lemmatize("initialize") 
    return sw, lem

stop_words, lemmatizer = load_nltk_resources()

def clean_and_lemmatize(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)        # remove URLs
    text = re.sub(r"@\w+", "", text)           # remove mentions
    text = re.sub(r"#\w+", "", text)           # remove hashtags
    text = re.sub(r"[^a-z\s]", "", text)       # keep only letters
    
    # Lemmatization and stopword removal
    words = [lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words]
    return " ".join(words).strip()

# Load models
@st.cache_resource
def load_models():
    vectorizer = joblib.load('Models/tfidf_vectorizer.pkl')
    model = joblib.load('Models/best_sentiment_model.pkl')
    return vectorizer, model

try:
    vectorizer, model = load_models()
    models_loaded = True
except Exception as e:
    st.error(f"Error loading models: {e}")
    models_loaded = False

st.title("Sentiment Analysis Model 🎭")
st.write("Enter some text below to predict its sentiment!")

user_input = st.text_area("Text to analyze:", "I am having a wonderful day!")

if st.button("Predict Sentiment"):
    if not models_loaded:
        st.warning("Models are not loaded properly. Please check the .pkl files.")
    elif user_input.strip() != "":
        # Preprocess and vectorize
        cleaned_input = clean_and_lemmatize(user_input)
        text_vectorized = vectorizer.transform([cleaned_input])
        
        if text_vectorized.nnz == 0:
            st.warning("The model didn't recognize any meaningful words in your text (it hasn't seen them during training). Unable to confidently predict sentiment.")
        else:
            # Predict
            prediction = model.predict(text_vectorized)
            
            st.subheader("Result:")
            st.success(f"The predicted sentiment is: **{prediction[0]}**")
    else:
        st.warning("Please enter some text first.")
