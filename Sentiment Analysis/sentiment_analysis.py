import pandas as pd
import re
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from wordcloud import WordCloud

print("========== SENTIMENT ANALYSIS PROJECT ==========")
df = pd.read_csv("Sentiment dataset.csv")
print("\nDataset Loaded Successfully")
df = df[['Text', 'Sentiment']]
df.dropna(inplace=True)
df['Sentiment'] = df['Sentiment'].astype(str).str.strip()
print("\nDataset Shape:", df.shape)
positive_words = [
    'positive','joy','happiness','love','excitement',
    'contentment','happy','delight','gratitude'
]
negative_words = [
    'negative','anger','fear','sadness','hate',
    'disgust','bad','frustration','anxiety'
]
def map_sentiment(sent):
    sent = str(sent).strip().lower()
    if sent in positive_words:
        return "Positive"
    elif sent in negative_words:
        return "Negative"
    else:
        return "Neutral"
df['Sentiment'] = df['Sentiment'].apply(map_sentiment)
print("\nSentiment Distribution:")
print(df['Sentiment'].value_counts())
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text
df['Clean_Text'] = df['Text'].apply(clean_text)
print("\nText Cleaning Completed")
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['Clean_Text'])
y = df['Sentiment']
print("\nFeature Matrix Shape:", X.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print("\nTrain Shape:", X_train.shape)
print("Test Shape:", X_test.shape)
model = MultinomialNB()
model.fit(X_train, y_train)
print("\nModel Training Completed")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy Score:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
df['Sentiment'].value_counts().plot(kind='bar')
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.show()
all_text = " ".join(df['Clean_Text'])
wordcloud = WordCloud(
    width=800,
    height=400,
    background_color='white'
).generate(all_text)
plt.figure(figsize=(10,5))
plt.imshow(wordcloud)
plt.axis("off")
plt.title("Word Cloud")
plt.show()
sample_texts = [
    "I am very happy today",
    "This is the worst day",
    "I went to school"
]
sample_clean = [clean_text(text) for text in sample_texts]
sample_vector = vectorizer.transform(sample_clean)
predictions = model.predict(sample_vector)
print("\nSample Predictions:")
for text, pred in zip(sample_texts, predictions):
    print(f"{text} --> {pred}")
print("\n========== PROJECT COMPLETED SUCCESSFULLY ==========")