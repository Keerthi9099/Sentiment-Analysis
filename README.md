# Sentiment Analysis Using Machine Learning

## Project Overview

This project performs Sentiment Analysis on social media text data using Machine Learning techniques. The model classifies text into three categories: Positive, Negative, and Neutral. The project covers data preprocessing, feature extraction, model training, evaluation, and visualization.

## Dataset

The dataset contains social media posts with sentiment labels and additional information such as:

- Text
- Sentiment
- Timestamp
- User
- Platform
- Country

Total Records: **732**

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- WordCloud

## Project Workflow

### 1. Data Loading
The dataset was loaded using Pandas and inspected for structure and missing values.

### 2. Data Cleaning
- Removed unnecessary columns
- Selected Text and Sentiment columns
- Checked for missing values

### 3. Sentiment Simplification
Different sentiment labels were grouped into:

- Positive
- Negative
- Neutral

This helped improve model performance and reduced complexity.

### 4. Text Preprocessing
The text data was cleaned by:

- Converting text to lowercase
- Removing special characters
- Removing punctuation
- Removing extra spaces

### 5. Feature Extraction
TF-IDF Vectorization was used to convert text into numerical features.

Feature Matrix Shape: **(732, 2421)**

### 6. Train-Test Split
- Training Data: 80%
- Testing Data: 20%

Training Shape: **(585, 2421)**

Testing Shape: **(147, 2421)**

### 7. Model Training
A Multinomial Naive Bayes classifier was trained using the processed dataset.

### 8. Model Evaluation
The model was evaluated using:

- Accuracy Score
- Classification Report
- Confusion Matrix

**Accuracy Achieved: 71.43%**

### 9. Data Visualization
The project generates:

- Sentiment Distribution Chart
- Word Cloud

## Results

Sentiment Distribution:

- Neutral: 512
- Positive: 185
- Negative: 35

The model successfully classified text sentiments and achieved an accuracy of **71.43%**.

## Project Structure

Sentiment Analysis

├── Sentiment dataset.csv  
├── sentiment_analysis.py  
├── sentiment_distribution.png  
├── wordcloud.png  
└── README.md

## How to Run

Install Required Libraries:

pip install pandas numpy matplotlib seaborn scikit-learn wordcloud

## Conclusion

This project demonstrates how Machine Learning and Natural Language Processing can be used to analyze text data and classify sentiments. Using TF-IDF Vectorization and Naive Bayes Classification, the model successfully predicts sentiment and provides meaningful visual insights through charts and word clouds.

## Internship Project

Organization: Codveda Technologies

Project Title: Sentiment Analysis Using Machine Learning


This version is shorter, cleaner, and looks professional on GitHub as well as in internship submissions.
