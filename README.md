# Sentiment Analysis using Machine Learning

## Overview
This project focuses on building a Machine Learning model to automatically classify the sentiment of textual data. It provides a full pipeline from data preprocessing and exploratory data analysis to model training and deployment via an interactive Streamlit web interface.

## Problem Statement
With the vast amount of user-generated content on social media and other platforms, automatically understanding the sentiment (e.g., Positive, Negative, Neutral) behind text is crucial for businesses and analysts. The goal of this project is to develop a reliable text classification model that can accurately predict the sentiment of a given statement based on a diverse dataset.

## Dataset
- **Raw Data:** `sentimentdataset.csv` containing text alongside various attributes (Sentiment, Timestamp, User, Platform, Hashtags, Retweets, Likes, Country, Year, Month, Day, Hour).
- **Processed Data:** `cleaned_sentiment_dataset.csv` contains the preprocessed version of the raw dataset, ready for model training.

## Tools and Technologies
- **Python**: Core programming language.
- **Pandas & NumPy**: For data manipulation and numerical operations.
- **Matplotlib, Seaborn & WordCloud**: For Exploratory Data Analysis (EDA) and data visualization.
- **NLTK**: For text preprocessing, stopword removal, and lemmatization.
- **Scikit-Learn**: For feature extraction (`TfidfVectorizer`) and training machine learning models.
- **Joblib**: For saving and loading the trained models.
- **Streamlit**: For creating an interactive web application.

## Project Structure
```text
Sentiment-Analysis-Using-ML/
│
├── App/
│   └── app.py
│
├── Data/
│   ├── sentimentdataset.csv
│   └── cleaned_sentiment_dataset.csv
│
├── Models/
│   ├── best_sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── Notebooks/
│   └── Analysis.ipynb
│
├── Scripts/
│   ├── train_model.py
│   ├── generate_dict.py
│   └── test_inference.py
│
├── Config/
│   └── sentiment_mapping.json
│
├── requirements.txt
└── README.md
```

## Methods
1. **Data Inspection & Cleaning:** Checked for missing values, handled nulls, and prepared the text data.
2. **Exploratory Data Analysis (EDA):** Visualized sentiment distributions, platform-wise sentiments, and generated word clouds to understand common terms.
3. **Text Preprocessing:** Converted text into numerical features using `TfidfVectorizer` after applying extensive cleaning, stopword removal, and lemmatization via NLTK.
4. **Model Training:** Trained multiple classification models and evaluated their performance. The best performing model (LinearSVC) was exported for deployment.
5. **Robust Inference:** Developed an exact mirror of the training preprocessing pipeline for the Streamlit app to prevent training-serving skew. Added graceful handling of Out-Of-Vocabulary (OOV) inputs to prevent biased predictions.

## Key Insights
- The dataset contains diverse sentiments across various platforms (Twitter, Instagram, Facebook).
- Positive, Joy, and Excitement are among the most frequent sentiments in the dataset.
- TF-IDF effectively captures the importance of words, allowing traditional ML models to perform well on text classification tasks.

## How to Run this Project?
1. **Navigate to the project directory** where the files are located.
2. **Install the dependencies:**
   Open your terminal/command prompt and run:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the Web App:** 
   Execute the following command in your terminal to start the Streamlit application:
   ```bash
   streamlit run App/app.py
   ```
4. **Train the Model (Optional):** If you want to retrain the model, run:
   ```bash
   python Scripts/train_model.py
   ```
5. **Test the Model:** Open the provided local URL in your browser, type a sentence into the text box, and click predict!
*(Optional: Open `Notebooks/Analysis.ipynb` in Jupyter Notebook or VS Code to see the data analysis and training process.)*

## Results & Conclusion
The project successfully demonstrates how to classify text sentiment using classic Machine Learning algorithms. The final model (`best_sentiment_model.pkl`) alongside the vectorizer (`tfidf_vectorizer.pkl`) can reliably predict sentiment on unseen data. By deploying it via Streamlit with a highly robust inference pipeline that mitigates training-serving skew and handles unknown vocabulary gracefully, the model becomes an accessible and valuable tool for automated text analysis.
