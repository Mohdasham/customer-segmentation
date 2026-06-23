# sentiment_analyzer.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re

def clean_text(text):
    text = re.sub(r'http\S+', '', text)        # Remove URLs
    text = re.sub(r'@\w+', '', text)           # Remove mentions
    text = re.sub(r'[^a-zA-Z\s]', '', text)    # Keep only letters
    return text.lower().strip()

#Sample dataset
data = {
    'text': [
        "I love this product, it's amazing!",
        "Terrible experience, never buying again",
        "It's okay, nothing special",
        "Absolutely fantastic! Best purchase ever!",
        "Waste of money, broke in a week",
        "Pretty good for the price",
        "Outstanding quality, highly recommend!",
        "Disappointed with the service",
        "Average product, does the job",
        "Exceeded my expectations completely!",
        "Horrible! Customer support is awful",
        "Great value for money",
    ],
    'label': [1, 0, 2, 1, 0, 1, 1, 0, 2, 1, 0, 1]  # 0=neg, 1=pos, 2=neutral
}

df = pd.DataFrame(data)
df['clean_text'] = df['text'].apply(clean_text)

# VADER Analysis
analyzer = SentimentIntensityAnalyzer()

def vader_sentiment(text):
    scores = analyzer.polarity_scores(text)
    if scores['compound'] >= 0.05:
        return 'POSITIVE'
    elif scores['compound'] <= -0.05:
        return 'NEGATIVE'
    else:
        return 'NEUTRAL'

df['vader_sentiment'] = df['text'].apply(vader_sentiment)

#ML Model(Logistic Regression + TF-IDF)
vectorizer = TfidfVectorizer(max_features=1000)
X = vectorizer.fit_transform(df['clean_text'])
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

print("📊 Results:")
print(df[['text', 'vader_sentiment']].to_string())

#Interactive mode
print("\n🔍 Live Sentiment Analyzer (type 'quit' to exit)")
while True:
    user_input = input("\nEnter text: ")
    if user_input.lower() == 'quit':
        break
    vader_result = vader_sentiment(user_input)
    scores = analyzer.polarity_scores(user_input)
    print(f"  VADER: {vader_result}")
    print(f"  Scores: Pos={scores['pos']:.2f}, Neg={scores['neg']:.2f}, Compound={scores['compound']:.2f}")