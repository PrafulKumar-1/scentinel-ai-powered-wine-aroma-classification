import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

# Download required NLTK data (only needs to be done once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Synthetic dataset
data = {
    'aroma_description': [
        "Fruity with notes of cherry and plum.",
        "Earthy with hints of mushroom and forest floor.",
        "Floral with aromas of rose and violet.",
        "Spicy with notes of pepper and clove.",
        "Fruity and floral with peach and honeysuckle.",
        "Earthy and spicy with truffle and cinnamon.",
        "Fruity, cherry, and a hint of oak.",
        "Earthy, mushroom, and forest floor notes.",
        "Floral, rose, and violet aromas.",
        "Spicy, pepper, and clove notes.",
    ],
    'wine_type': [
        'Red',
        'Red',
        'White',
        'Red',
        'White',
        'Red',
        'Red',
        'Red',
        'White',
        'Red'
    ]
}

df = pd.DataFrame(data)

# Text Preprocessing
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if not w in stop_words and w.isalnum()]
    return " ".join(tokens)

df['processed_aroma'] = df['aroma_description'].apply(preprocess_text)

# Feature Extraction (TF-IDF)
tfidf_vectorizer = TfidfVectorizer(max_features=100)  # Limit features for simplicity
X = tfidf_vectorizer.fit_transform(df['processed_aroma'])
y = df['wine_type']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model Training (Multinomial Naive Bayes)
model = MultinomialNB()
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")

# Example prediction
new_aroma = ["A hint of dark fruit and spice"]
new_aroma_processed = [preprocess_text(text) for text in new_aroma]
new_aroma_vectorized = tfidf_vectorizer.transform(new_aroma_processed)
prediction = model.predict(new_aroma_vectorized)[0]
print(f"Predicted wine type for '{new_aroma[0]}': {prediction}")