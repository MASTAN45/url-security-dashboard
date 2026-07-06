"""
model.py  –  URL Security Intelligence Dashboard
Fixed: returns a plain tuple of exactly 7 values, no ambiguity.
"""

import glob
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


def load_dataset():
    """Find and load the first CSV in the current directory."""
    csv_files = glob.glob("*.csv")
    if not csv_files:
        raise FileNotFoundError(
            "No CSV file found. Place your dataset (URL, Label) in the project folder."
        )
    dataset_name = csv_files[0]
    df = pd.read_csv(dataset_name)
    return df, dataset_name


def preprocess_data(df):
    """Clean dataset and encode labels: good→1, bad→0."""
    df = df.dropna(subset=["URL", "Label"])
    df = df.drop_duplicates()
    df = df.copy()
    df["Label"] = df["Label"].astype(str).str.strip().str.lower()
    df = df[df["Label"].isin(["good", "bad"])].reset_index(drop=True)
    df["Label"] = df["Label"].map({"good": 1, "bad": 0})
    return df


def train_model():
    """
    Full ML pipeline.

    Returns a tuple of exactly 7 items:
        (df, model, vectorizer, prediction, mse, r2, stats)
    """
    # 1. Load
    df, dataset_name = load_dataset()

    # 2. Validate columns
    for col in ["URL", "Label"]:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in dataset.")

    # 3. Preprocess
    df = preprocess_data(df)

    # 4. Features
    X = df["URL"].astype(str).values
    y = df["Label"].values.astype(float)

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                 max_features=10_000, sublinear_tf=True)
    X_vec = vectorizer.fit_transform(X)

    # 5. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.20, random_state=42
    )

    # 6. Train
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 7. Evaluate
    prediction = model.predict(X_test)
    prediction = np.clip(prediction, 0.0, 1.0)

    mse = float(mean_squared_error(y_test, prediction))
    r2  = float(r2_score(y_test, prediction))

    # 8. Stats dict
    stats = {
        "dataset_name":  dataset_name,
        "rows":          int(len(df)),
        "columns":       int(len(df.columns)),
        "missing_values": 0,
        "duplicate_rows": 0,
        "good_urls":     int((df["Label"] == 1).sum()),
        "bad_urls":      int((df["Label"] == 0).sum()),
        "mse":           round(mse, 4),
        "r2":            round(r2,  4),
    }

    # Return exactly 7 values — always
    return df, model, vectorizer, prediction, mse, r2, stats
