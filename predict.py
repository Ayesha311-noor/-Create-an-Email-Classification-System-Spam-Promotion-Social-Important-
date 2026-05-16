import joblib
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Load model
model = joblib.load("model.pkl")

# Load vectorizer
vectorizer = joblib.load("vectorizer.pkl")

# Initialize
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Cleaning function
def clean_text(text):

    # Lowercase
    text = text.lower()

    # Remove special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Tokenization
    words = text.split()

    # Remove stopwords
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# User input
email = input("Enter Email Text: ")

# Clean text
cleaned_email = clean_text(email)

# Convert to vector
vector_input = vectorizer.transform([cleaned_email])

# Prediction
prediction = model.predict(vector_input)[0]

# Confidence score
probability = model.predict_proba(vector_input)

confidence = max(probability[0]) * 100

# Output
print("\nCategory:", prediction)

print("Confidence:", round(confidence, 2), "%")