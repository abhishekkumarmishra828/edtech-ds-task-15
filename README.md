# Edtech Solution DS Task 15 - NLP Basics Text Classification

## Task

Perform NLP text classification on IMDB-style reviews.

## Objective

The objective is to understand a basic NLP pipeline by preprocessing text, converting text into TF-IDF vectors, and training a Naive Bayes classifier for sentiment analysis.

## What I Did

- Created an IMDB-style movie reviews dataset.
- Performed tokenization.
- Removed stopwords.
- Applied simple stemming.
- Converted processed text into TF-IDF vectors.
- Trained a Multinomial Naive Bayes classifier.
- Evaluated the classifier using accuracy, precision, recall, and F1-score.
- Saved processed data, metrics, model summary, and report.
- Added interview questions and answers.

## Dataset

File: `imdb_reviews.csv`

Columns:

- `review`
- `sentiment`

Target classes:

- `positive`
- `negative`

## Files Included

- `nlp_text_classification.py` - complete NLP pipeline code
- `imdb_reviews.csv` - raw review dataset
- `processed_reviews.csv` - tokenized and stemmed text output
- `tfidf_features.csv` - TF-IDF feature table
- `processed_data_metrics.json` - evaluation metrics and NLP stats
- `text_classifier_summary.json` - model and vectorizer summary
- `task15_nlp_report.txt` - detailed project report
- `interview_questions.md` - interview questions and answers
- `requirements.txt` - required libraries

## How to Run

```bash
python nlp_text_classification.py
```

## Final Outcome

The project demonstrates a complete text classification workflow. Raw reviews are cleaned, tokenized, stemmed, vectorized using TF-IDF, and classified using Naive Bayes.
