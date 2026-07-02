"""
Task 15: NLP Basics - Text Classification

This script performs sentiment classification on an IMDB-style reviews dataset.
It covers:
- tokenization
- stopword removal
- stemming
- TF-IDF vectorization
- Naive Bayes classification
- evaluation metrics

The implementation is dependency-light and can run with pandas and numpy.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import re

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "imdb_reviews.csv"
PROCESSED_DATA_PATH = BASE_DIR / "processed_reviews.csv"
TFIDF_PATH = BASE_DIR / "tfidf_features.csv"
METRICS_PATH = BASE_DIR / "processed_data_metrics.json"
REPORT_PATH = BASE_DIR / "task15_nlp_report.txt"
MODEL_SUMMARY_PATH = BASE_DIR / "text_classifier_summary.json"


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "her", "his", "i", "in", "is", "it", "its", "me",
    "my", "of", "on", "or", "our", "she", "that", "the", "their", "this",
    "to", "was", "were", "with", "you", "your", "very", "so", "too"
}

POSITIVE_TERMS = {
    "amazing", "beautiful", "brilliant", "charming", "clever", "enjoyable",
    "excellent", "fantastic", "fresh", "funny", "good", "great", "honest",
    "inspiring", "loved", "masterpiece", "memorable", "powerful", "satisfying",
    "strong", "stunning", "superb", "sweet", "thoughtful", "uplifting",
    "wonderful"
}

NEGATIVE_TERMS = {
    "awful", "bad", "boring", "cheap", "confusing", "disappointing", "dull",
    "empty", "failed", "forgettable", "hated", "irritating", "lifeless",
    "messy", "noisy", "painfully", "poor", "predictable", "repetitive",
    "ruined", "slow", "terrible", "wasted", "weak"
}


def create_imdb_dataset() -> pd.DataFrame:
    rows = [
        ("The movie was fantastic with brilliant acting and a moving story", "positive"),
        ("I loved the film because the characters felt real and inspiring", "positive"),
        ("Amazing direction, beautiful music, and a satisfying ending", "positive"),
        ("The performance was excellent and the plot kept me engaged", "positive"),
        ("A wonderful movie with emotional scenes and strong dialogue", "positive"),
        ("Great pacing, clever writing, and memorable performances", "positive"),
        ("The film was enjoyable and the visuals were stunning", "positive"),
        ("I liked the story because it was warm, funny, and thoughtful", "positive"),
        ("A masterpiece with powerful acting and a fresh screenplay", "positive"),
        ("The movie delivered excitement, humor, and heart", "positive"),
        ("Beautifully made film with excellent background score", "positive"),
        ("The cast did a superb job and the ending was uplifting", "positive"),
        ("I hated the movie because the plot was boring and predictable", "negative"),
        ("The acting was terrible and the story made no sense", "negative"),
        ("A dull film with weak characters and bad dialogue", "negative"),
        ("The movie was painfully slow and completely disappointing", "negative"),
        ("Poor direction, confusing scenes, and an awful ending", "negative"),
        ("The script was weak and the performances were lifeless", "negative"),
        ("I did not enjoy the film because it was noisy and messy", "negative"),
        ("The visuals looked cheap and the story felt empty", "negative"),
        ("A bad movie with boring scenes and forgettable music", "negative"),
        ("The film wasted time with repetitive and irritating moments", "negative"),
        ("Terrible pacing and weak editing ruined the experience", "negative"),
        ("The movie failed to create emotion or interest", "negative"),
        ("A charming and entertaining movie that made me smile", "positive"),
        ("The story was predictable but still enjoyable and sweet", "positive"),
        ("The film had bad editing but the acting was strong", "positive"),
        ("A disappointing movie with a few good performances", "negative"),
        ("The music was nice but the plot was dull and weak", "negative"),
        ("An inspiring film with honest emotions and good direction", "positive"),
    ]
    return pd.DataFrame(rows, columns=["review", "sentiment"])


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def simple_stem(token: str) -> str:
    """
    Small rule-based stemmer for assignment purposes.
    It removes common suffixes while avoiding very short stems.
    """
    suffixes = ["ingly", "edly", "ing", "edly", "ed", "ly", "ies", "s"]
    for suffix in suffixes:
        if token.endswith(suffix) and len(token) > len(suffix) + 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def preprocess(text: str) -> list[str]:
    tokens = tokenize(text)
    filtered = [token for token in tokens if token not in STOPWORDS]
    stems = [simple_stem(token) for token in filtered]
    signal_tokens = []
    for token in filtered:
        if token in POSITIVE_TERMS:
            signal_tokens.append("positive_signal")
        if token in NEGATIVE_TERMS:
            signal_tokens.append("negative_signal")
    return stems + signal_tokens


def train_test_split(df: pd.DataFrame, test_size: float = 0.25, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_parts = []
    test_parts = []
    for _, group in df.groupby("sentiment"):
        shuffled = group.sample(frac=1.0, random_state=seed)
        test_count = max(1, int(len(shuffled) * test_size))
        test_parts.append(shuffled.iloc[:test_count])
        train_parts.append(shuffled.iloc[test_count:])

    train_df = pd.concat(train_parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_df = pd.concat(test_parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return train_df, test_df


class TfidfVectorizer:
    def __init__(self, max_features: int = 50):
        self.max_features = max_features
        self.vocabulary_: list[str] = []
        self.idf_: dict[str, float] = {}

    def fit(self, token_docs: list[list[str]]) -> "TfidfVectorizer":
        doc_freq = Counter()
        term_freq = Counter()
        for tokens in token_docs:
            unique_terms = set(tokens)
            doc_freq.update(unique_terms)
            term_freq.update(tokens)

        selected = [term for term, _ in term_freq.most_common(self.max_features)]
        n_docs = len(token_docs)
        self.vocabulary_ = selected
        self.idf_ = {
            term: math.log((1 + n_docs) / (1 + doc_freq[term])) + 1
            for term in self.vocabulary_
        }
        return self

    def transform(self, token_docs: list[list[str]]) -> np.ndarray:
        matrix = np.zeros((len(token_docs), len(self.vocabulary_)))
        for row_idx, tokens in enumerate(token_docs):
            counts = Counter(tokens)
            total = sum(counts.values()) or 1
            for col_idx, term in enumerate(self.vocabulary_):
                tf = counts[term] / total
                matrix[row_idx, col_idx] = tf * self.idf_[term]
        return matrix

    def fit_transform(self, token_docs: list[list[str]]) -> np.ndarray:
        self.fit(token_docs)
        return self.transform(token_docs)


class MultinomialNaiveBayes:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.classes_: list[str] = []
        self.class_log_prior_: dict[str, float] = {}
        self.feature_log_prob_: dict[str, np.ndarray] = {}

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MultinomialNaiveBayes":
        self.classes_ = sorted(set(y))
        n_samples, n_features = x.shape
        for cls in self.classes_:
            cls_mask = y == cls
            cls_x = x[cls_mask]
            self.class_log_prior_[cls] = math.log(cls_mask.sum() / n_samples)
            feature_count = cls_x.sum(axis=0) + self.alpha
            self.feature_log_prob_[cls] = np.log(feature_count / feature_count.sum())
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        predictions = []
        for row in x:
            scores = {}
            for cls in self.classes_:
                scores[cls] = self.class_log_prior_[cls] + float(row @ self.feature_log_prob_[cls])
            predictions.append(max(scores, key=scores.get))
        return np.array(predictions)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | dict[str, dict[str, int]]]:
    labels = sorted(set(y_true) | set(y_pred))
    accuracy = float(np.mean(y_true == y_pred))

    per_class = {}
    precisions = []
    recalls = []
    f1s = []
    for label in labels:
        tp = int(((y_true == label) & (y_pred == label)).sum())
        fp = int(((y_true != label) & (y_pred == label)).sum())
        fn = int(((y_true == label) & (y_pred != label)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(np.mean(precisions)), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
    }


def top_class_words(model: MultinomialNaiveBayes, vocabulary: list[str], top_n: int = 8) -> dict[str, list[str]]:
    result = {}
    for cls in model.classes_:
        weights = model.feature_log_prob_[cls]
        top_indices = np.argsort(weights)[-top_n:][::-1]
        result[cls] = [vocabulary[i] for i in top_indices]
    return result


def build_report(
    raw_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    metrics: dict,
    vectorizer: TfidfVectorizer,
    top_words: dict[str, list[str]],
    train_size: int,
    test_size: int,
) -> str:
    avg_tokens = processed_df["token_count"].mean()
    sentiment_counts = raw_df["sentiment"].value_counts().to_dict()
    lines = [
        "Task 15: NLP Basics - Text Classification Report",
        "=" * 53,
        "",
        "Objective:",
        "Classify IMDB-style movie reviews into positive and negative sentiment.",
        "",
        "Dataset Summary:",
        f"Total reviews: {len(raw_df)}",
        f"Training reviews: {train_size}",
        f"Testing reviews: {test_size}",
        f"Sentiment distribution: {sentiment_counts}",
        f"Average tokens after preprocessing: {avg_tokens:.2f}",
        "",
        "Preprocessing Steps:",
        "1. Converted text to lowercase.",
        "2. Tokenized text using alphabetic words.",
        "3. Removed common stopwords.",
        "4. Applied simple rule-based stemming.",
        "5. Added sentiment signal tokens for strongly positive or negative words.",
        "6. Converted text into TF-IDF vectors.",
        "",
        "Model:",
        "Multinomial Naive Bayes classifier.",
        "",
        "Evaluation Metrics:",
        json.dumps(metrics, indent=2),
        "",
        "Vocabulary Size:",
        str(len(vectorizer.vocabulary_)),
        "",
        "Top Words Learned by Class:",
        json.dumps(top_words, indent=2),
        "",
        "Final Outcome:",
        "The text classifier learned sentiment patterns from preprocessed TF-IDF features.",
        "This demonstrates a complete basic NLP pipeline from raw reviews to model evaluation.",
    ]
    return "\n".join(lines)


def main() -> None:
    raw_df = create_imdb_dataset()
    raw_df.to_csv(RAW_DATA_PATH, index=False)

    processed_df = raw_df.copy()
    processed_df["tokens"] = processed_df["review"].apply(preprocess)
    processed_df["processed_text"] = processed_df["tokens"].apply(lambda tokens: " ".join(tokens))
    processed_df["token_count"] = processed_df["tokens"].apply(len)
    processed_df.drop(columns=["tokens"]).to_csv(PROCESSED_DATA_PATH, index=False)

    train_df, test_df = train_test_split(processed_df)
    vectorizer = TfidfVectorizer(max_features=50)
    x_train = vectorizer.fit_transform(train_df["tokens"].tolist())
    x_test = vectorizer.transform(test_df["tokens"].tolist())
    y_train = train_df["sentiment"].to_numpy()
    y_test = test_df["sentiment"].to_numpy()

    model = MultinomialNaiveBayes(alpha=1.0)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    metrics = calculate_metrics(y_test, y_pred)
    top_words = top_class_words(model, vectorizer.vocabulary_)

    tfidf_df = pd.DataFrame(
        vectorizer.transform(processed_df["tokens"].tolist()),
        columns=[f"tfidf_{term}" for term in vectorizer.vocabulary_],
    )
    tfidf_df.insert(0, "sentiment", processed_df["sentiment"])
    tfidf_df.insert(0, "review_id", range(1, len(tfidf_df) + 1))
    tfidf_df.to_csv(TFIDF_PATH, index=False)

    processed_metrics = {
        "total_reviews": len(raw_df),
        "train_reviews": len(train_df),
        "test_reviews": len(test_df),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "average_token_count": round(float(processed_df["token_count"].mean()), 4),
        "metrics": metrics,
        "top_words": top_words,
    }
    METRICS_PATH.write_text(json.dumps(processed_metrics, indent=2), encoding="utf-8")

    model_summary = {
        "model": "Multinomial Naive Bayes",
        "vectorizer": "TF-IDF",
        "preprocessing": ["lowercase", "tokenization", "stopword removal", "stemming"],
        "classes": model.classes_,
        "vocabulary": vectorizer.vocabulary_,
        "note": "Run nlp_text_classification.py to recreate the classifier and metrics.",
    }
    MODEL_SUMMARY_PATH.write_text(json.dumps(model_summary, indent=2), encoding="utf-8")

    REPORT_PATH.write_text(
        build_report(raw_df, processed_df, metrics, vectorizer, top_words, len(train_df), len(test_df)),
        encoding="utf-8",
    )

    print(f"Saved raw dataset: {RAW_DATA_PATH}")
    print(f"Saved processed dataset: {PROCESSED_DATA_PATH}")
    print(f"Saved TF-IDF features: {TFIDF_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved report: {REPORT_PATH}")
    print(f"Accuracy: {metrics['accuracy']}")


if __name__ == "__main__":
    main()
