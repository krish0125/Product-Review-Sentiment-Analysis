
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import urllib.request
import zipfile
import io
import re

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"
OUTPUT.mkdir(exist_ok=True)

# 1. Automatically download dataset
print("Downloading product reviews dataset...")

url = (
    "https://archive.ics.uci.edu/static/public/"
    "331/sentiment+labelled+sentences.zip"
)

with urllib.request.urlopen(url, timeout=60) as response:
    content = response.read()

with zipfile.ZipFile(io.BytesIO(content)) as archive:
    filename = next(
        name for name in archive.namelist()
        if name.endswith("/amazon_cells_labelled.txt")
        and not name.startswith("__MACOSX")
    )

    with archive.open(filename) as file:
        df = pd.read_csv(
            file,
            sep="\t",
            names=["review", "sentiment"],
            quoting=3
        )

# 2. Clean review text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return " ".join(text.split())


df = df.dropna().copy()
df["review"] = df["review"].apply(clean_text)
df = df[df["review"] != ""]

# Remove conflicting labels and duplicates
df = df[
    df.groupby("review")["sentiment"]
    .transform("nunique") == 1
]
df = df.drop_duplicates(subset="review")

print("Total cleaned reviews:", len(df))

# 3. Split training and testing data
X = df["review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Convert text to numbers and train ML model
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

# 5. Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

report = f"""
===== SENTIMENT ANALYSIS REPORT =====

Total Reviews: {len(df)}
Training Reviews: {len(X_train)}
Testing Reviews: {len(X_test)}

Accuracy: {accuracy * 100:.2f}%
F1 Score: {f1:.4f}

{classification_report(
    y_test,
    predictions,
    target_names=["Negative", "Positive"],
    zero_division=0
)}
"""

print(report)

(OUTPUT / "model_report.txt").write_text(
    report, encoding="utf-8"
)

# 6. Generate confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Negative", "Positive"],
    cmap="Blues"
)

plt.title("Sentiment Analysis - Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT / "confusion_matrix.png", dpi=200)
plt.close()

# 7. Generate model performance chart
plt.figure(figsize=(7, 5))

scores = np.array([accuracy, f1]) * 100

plt.bar(
    ["Accuracy", "F1 Score"],
    scores,
    color=["royalblue", "seagreen"]
)

plt.ylim(0, 100)
plt.ylabel("Score (%)")
plt.title("Model Performance")

for i, score in enumerate(scores):
    plt.text(i, score + 1, f"{score:.2f}%", ha="center")

plt.tight_layout()
plt.savefig(OUTPUT / "model_performance.png", dpi=200)
plt.close()

# 8. Predict new product reviews
print("\nModel trained successfully!")
print("Enter a product review to predict its sentiment.")
print("Type 'exit' to close the application.")

while True:
    review = input("\nEnter review: ").strip()

    if review.lower() == "exit":
        print("Thank you!")
        break

    cleaned = clean_text(review)

    if not cleaned:
        print("Please enter a valid review.")
        continue

    prediction = model.predict([cleaned])[0]

    if prediction == 1:
        print("Sentiment: POSITIVE")
    else:
        print("Sentiment: NEGATIVE")
