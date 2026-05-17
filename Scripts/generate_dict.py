import pandas as pd
import json
import nltk
nltk.download('vader_lexicon', quiet=True)
from nltk.sentiment import SentimentIntensityAnalyzer

sia = SentimentIntensityAnalyzer()
df = pd.read_csv('Data/sentimentdataset.csv')
sents = df['Sentiment'].str.strip().unique()
mapping = {}
for s in sents:
    score = sia.polarity_scores(s)['compound']
    if score > 0.05:
        mapping[s] = 'Positive'
    elif score < -0.05:
        mapping[s] = 'Negative'
    else:
        mapping[s] = 'Neutral'

with open('Config/sentiment_mapping.json', 'w') as f:
    json.dump(mapping, f, indent=4)
