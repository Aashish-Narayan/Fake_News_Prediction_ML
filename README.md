# Fake_News_Prediction_ML
A Machine Learning–based Fake News Prediction System built using Python. Utilizes Logistic Regression to classify news as real or fake with high accuracy. Includes data preprocessing, TF-IDF vectorization, model training, and prediction pipeline for reliable misinformation detection.

# Fake News Prediction using Machine Learning

This project aims to classify news articles as **Real** or **Fake** using Machine Learning. The model is built in **Python** using **Logistic Regression**, along with TF-IDF vectorization for text feature extraction.

##  Features

* Logistic Regression–based classification
* Text preprocessing (stemming, stopwords removal)
* TF-IDF vectorization
* Train–test split and accuracy evaluation
* Simple prediction pipeline

##  Libraries Used

```python
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
```

##  Dataset

The dataset contains labeled news articles indicating whether the news is **real** or **fake**.

##  How It Works

1. Load and explore the dataset
2. Preprocess text (cleaning, stemming, removing stopwords)
3. Convert text into numerical form using **TF-IDF**
4. Split into training and testing sets
5. Train the **Logistic Regression** model
6. Evaluate performance using **accuracy_score**
7. Predict on new text

##  Model Performance

The model achieves reliable accuracy for binary text classification using Logistic Regression.

##  Contributing

Feel free to fork the project and submit pull requests!

##  Show Support

If you liked this project, don’t forget to ⭐ the repo!
