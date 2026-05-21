# 📝 Amazon Reviews Sentiment Analysis

An NLP pipeline to classify Amazon product reviews into positive, negative, and neutral sentiments using text preprocessing, TF-IDF vectorization, and multiple machine learning models.

## Problem Statement

Analyze and classify the sentiment of Amazon product reviews to understand customer opinions across different brands. The project addresses class imbalance using oversampling techniques and compares multiple classifiers.

## Dataset

- **Source:** Amazon Product Reviews
- **Records:** 35,631 reviews
- **Features:** Brand, manufacturer, rating, review text, review title, recommendation flag
- **Target:** Sentiment (positive, negative, neutral) — derived using TextBlob polarity scores

## Approach

### 1. Text Preprocessing
- Lowercasing and special character removal
- Tokenization using NLTK
- Stopword removal and lemmatization
- Jaccard similarity analysis between original and cleaned text

### 2. Exploratory Data Analysis
- Sentiment distribution (funnel charts, count plots)
- Rating distribution and review length analysis
- Sentiment vs. rating correlation heatmap
- Brand-wise sentiment breakdown
- Bigram analysis for positive, negative, and neutral reviews
- Word clouds for each sentiment category
- Sarcasm detection (positive sentiment with low ratings)

### 3. Feature Engineering
- TF-IDF Vectorization for text features
- Word count and difference metrics
- Jaccard similarity scores

### 4. Class Imbalance Handling
- **RandomOverSampler** from imbalanced-learn to balance sentiment classes

### 5. Models Trained

| Model | Technique |
|-------|-----------|
| Logistic Regression | Baseline + Oversampled |
| Gradient Boosting | Oversampled |
| Random Forest | Oversampled |
| Multinomial Naive Bayes | Oversampled |
| SVM | Oversampled |

## Tech Stack

- **Language:** Python
- **NLP:** NLTK, spaCy, TextBlob
- **ML:** scikit-learn, imbalanced-learn
- **Visualization:** matplotlib, seaborn, Plotly, WordCloud

## How to Run

```bash
# Clone the repository
git clone https://github.com/pranav-1729-6174/Amazon-Reviews-Sentiment-Analysis.git
cd Amazon-Reviews-Sentiment-Analysis

# Install dependencies
pip install pandas numpy scikit-learn nltk textblob imbalanced-learn plotly wordcloud seaborn matplotlib spacy

# Open the notebook
jupyter notebook NLP_project_final_file.ipynb
```

## Key Findings

- Positive reviews heavily outnumber negative and neutral reviews (class imbalance)
- Jaccard scores and review length vary across sentiment categories
- Some reviews with low ratings were labeled positive — indicating potential sarcasm
- Oversampling improved model performance on minority classes

## Author

**Pranav Minumula**
- MS in Business Analytics, Governors State University
- [GitHub](https://github.com/pranav-1729-6174)
- [LinkedIn](https://www.linkedin.com/in/minimulapranav)
