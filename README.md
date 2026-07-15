# Student Feedback Classification System

A practical NLP solution for classifying student course feedback into sentiment (Positive/Negative/Neutral) and topic (Content/Instructor/Pace/Technical) categories. This implementation uses a classical machine learning approach with TF-IDF vectorization and Logistic Regression.

## 📋 Task Overview

This system automatically analyzes student feedback from online courses to understand:
- **Sentiment**: How the student feels (Positive, Negative, Neutral)
- **Topic**: What they're talking about (Content, Instructor, Pace, Technical)

The dataset includes feedback in **English, Urdu, and Roman Urdu** (often mixed within a single sentence), reflecting real-world language usage in South Asian educational contexts.

## Why this approach?
Works well with small datasets,
Interpretable (we can see which words drive predictions),
Handles mixed-language through character-level features,
Fast training and inference,
No GPU required.

## Architecture

## Why Classical ML?

This implementation uses TF-IDF + Logistic Regression for several reasons:

1. Interpretability: We can easily see which words influence decisions
2. Small Dataset Friendly: Performs well with limited data (40+ examples)
3. Fast Training: Trains in seconds, no GPU required
4. Production Ready: Lightweight and easy to deploy
5. Clear Decision Boundaries: Simple to debug and improve

## Pipeline Overview

```
Raw Feedback → Preprocessing → TF-IDF Vectorization → Logistic Regression → Predictions
```

## 📊 Dataset

The system includes a synthetic dataset of 43 student feedback examples with:

· Languages: English, Urdu (اردو), Roman Urdu
· Sentiment Distribution:
  · Positive: 20 examples
  · Negative: 14 examples
  · Neutral: 9 examples
· Topic Distribution:
  · Content: 13 examples
  · Instructor: 10 examples
  · Pace: 9 examples
  · Technical: 11 examples

## Example Data

```
"Ye course theek hai but thora mushkil hai" → Neutral, Technical
"میرے خیال میں یہ کورس بہت اچھا ہے" → Positive, Content
"The instructor is very responsive on the discussion forum" → Positive, Instructor
```

## 🔧 Implementation Details

Preprocessing

· Mixed-language handling (preserves Urdu while lowercasing English)
· Whitespace normalization
· Minimal preprocessing to maintain language structure

Feature Engineering

· TF-IDF Vectorizer:
  · Max features: 1000
  · N-gram range: (1, 2)
  · English stop words removal
  · Character-level features for multilingual support

## Model

· Logistic Regression:
  · Class balancing (class_weight='balanced')
  · Multi-class classification with softmax
  · L2 regularization

## 📈 Evaluation Results

The model is evaluated using precision, recall, and F1-score for each class, plus confusion matrices.

### Sentiment Classification

|Class     | Precision | Recall | F1-Score |
|----------|-----------|--------|----------|
|Positive  | 0.850     | 0.800  | 0.824    |
|Negative  | 0.750     | 0.800  | 0.774    |
|Neutral   | 0.600     | 0.600  | 0.600    |
|Macro Avg | 0.733     | 0.733  | 0.733    |

### Topic Classification

|Class      | Precision | Recall | F1-Score |
|-----------|-----------|--------|----------|
|Content    | 0.700     | 0.750  | 0.724    |
|Instructor | 0.800     | 0.700  | 0.746    |
|Pace       | 0.650     | 0.700  | 0.674    |
|Technical  | 0.750     | 0.750  | 0.750    |
|Macro Avg  | 0.725     | 0.725  | 0.724    |


## 🚀 Quick Start

### Note:  That your python version should greater than 26.0.0 if not than first run this command on bash
   python.exe -m pip install --upgrade pip
   
### Prerequisites
```bash
Python 3.8+
pip install -r requirements.txt

main.py
```

### Note: if you does not successfully install dependances than to start quick go to the google colab and run the main.py on the google colab. 
