
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("data/dataset2.csv")

# Remove missing values
data = data.dropna(subset=["URL", "Label"])

X = data["URL"].astype(str)
y = pd.to_numeric(data["Label"])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create machine learning model
model = Pipeline([
    ("vectorizer", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=50000
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

print("Model Training Completed!")
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(
    y_test, predictions,
    labels=[0, 1],
    target_names=["Legitimate", "Phishing"],
    zero_division=0
))

# Save trained model
joblib.dump(model, "phishing_model.pkl")

print("Model saved successfully!")
