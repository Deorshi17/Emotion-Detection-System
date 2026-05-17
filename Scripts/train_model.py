# %% [markdown]
# # Sentiment Analysis using ML models (Improved)
# This notebook has been updated with advanced preprocessing (Lemmatization), manual label mapping, improved TF-IDF configuration, and GridSearchCV for advanced models like LinearSVC.

# %% [markdown]
# ### Step 1: Import Libraries

# %%
# Data handling
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter

# Text processing
import re
import string
import json
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

# Evaluation
from sklearn.metrics import accuracy_score, classification_report, f1_score
import joblib

# Ignore warnings
import warnings
warnings.filterwarnings("ignore")

# Download necessary NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Plot settings
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8,5)

# %% [markdown]
# ### Step 2: Load the Dataset and Mapping Dictionary

# %%
# Load the CSV file
df = pd.read_csv("Data/sentimentdataset.csv")

# Load the manual sentiment mapping dictionary
with open('Config/sentiment_mapping.json', 'r') as f:
    sentiment_mapping = json.load(f)

# Display first few rows
# print(df.head())

# %% [markdown]
# ### Step 3: Apply Manual Label Mapping
# We are grouping the extremely granular 279 emotion labels into 3 broad categories: Positive, Negative, and Neutral.

# %%
# Strip whitespace from labels and map them using the dictionary
df['Sentiment'] = df['Sentiment'].str.strip()
df['Mapped_Sentiment'] = df['Sentiment'].map(sentiment_mapping)

# Fill any unmapped sentiments with 'Neutral'
df['Mapped_Sentiment'] = df['Mapped_Sentiment'].fillna('Neutral')

print("\n--- Grouped Sentiment Classes ---")
print(df['Mapped_Sentiment'].value_counts())

# Plot the new distribution
plt.figure(figsize=(6,4))
sns.countplot(data=df, x='Mapped_Sentiment', palette='coolwarm')
plt.title('Grouped Sentiment Distribution (Positive, Negative, Neutral)')
plt.show()

# %% [markdown]
# ### Step 4: Text Preprocessing (Cleaning & Lemmatization)

# %%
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

df['Clean_Text'] = df['Text'].apply(clean_and_lemmatize)
# print(df[['Text', 'Clean_Text', 'Mapped_Sentiment']].head(10))

# %% [markdown]
# ### Step 5: Feature Extraction (TF-IDF)
# Improved TF-IDF configuration using bigrams, max_features=5000, and min_df=2.

# %%
# Improved TF-IDF
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1,2),
    min_df=2,
    max_df=0.95
)

X = tfidf.fit_transform(df['Clean_Text'])
y = df['Mapped_Sentiment']

# Train/Test Split with stratify=y to maintain class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

# %% [markdown]
# ### Step 6: Model Training & Hyperparameter Tuning
# We will evaluate multiple models, including LinearSVC, and focus on Macro F1-score.

# %%
# Base models for comparison
models = {
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "LinearSVC": LinearSVC(random_state=42)
}

results_acc = {}
results_f1 = {}

print("--- Base Models Evaluation ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    
    results_acc[name] = acc
    results_f1[name] = f1
    print(f"{name} -> Accuracy: {acc:.4f} | Macro F1: {f1:.4f}")

# %% [markdown]
# ### Hyperparameter Tuning for LinearSVC
# Since LinearSVC usually performs best on TF-IDF, let's tune it with GridSearchCV.

# %%
print("\n--- Tuning LinearSVC ---")
param_grid = {
    'C': [0.1, 0.5, 1.0, 5.0, 10.0],
    'penalty': ['l2'],
    'loss': ['hinge', 'squared_hinge']
}

grid_svc = GridSearchCV(LinearSVC(random_state=42), param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
grid_svc.fit(X_train, y_train)

best_svc = grid_svc.best_estimator_
y_pred_best = best_svc.predict(X_test)

best_acc = accuracy_score(y_test, y_pred_best)
best_f1 = f1_score(y_test, y_pred_best, average='macro')

print(f"Best LinearSVC Params: {grid_svc.best_params_}")
print(f"Tuned LinearSVC -> Accuracy: {best_acc:.4f} | Macro F1: {best_f1:.4f}")

# %% [markdown]
# ### Step 7: Final Evaluation & Saving Models

# %%
print("\nClassification Report (Best Model):")
print(classification_report(y_test, y_pred_best))

# Save the best model and vectorizer
joblib.dump(best_svc, "Models/best_sentiment_model.pkl")
joblib.dump(tfidf, "Models/tfidf_vectorizer.pkl")
print("\n--- Model and TF-IDF Vectorizer saved successfully! ---")

# Save the newly cleaned and mapped dataset
df.to_csv("Data/cleaned_sentiment_dataset.csv", index=False)
print("--- Cleaned dataset saved successfully! ---")
