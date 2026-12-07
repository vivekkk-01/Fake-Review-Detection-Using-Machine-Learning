# Fake Review Detection Using Machine Learning

## 📌 Project Overview

Fake Review Detection is a Machine Learning and Natural Language Processing (NLP) project that identifies whether an online product review is **FAKE (Computer-Generated)** or **REAL (Original Human-Written)**.

The project uses TF-IDF for text feature extraction and Logistic Regression for classification. A Streamlit web application allows users to enter a product review and receive an instant prediction.

## 🎯 Project Objectives

- Identify computer-generated product reviews using Machine Learning.
- Perform data cleaning and text preprocessing.
- Analyze review patterns using Exploratory Data Analysis (EDA).
- Convert textual data into numerical features using TF-IDF.
- Train and evaluate a Logistic Regression classifier.
- Develop an interactive Streamlit application for predictions.

## 📊 Dataset Information

The project uses a publicly available Fake Reviews Dataset.

| Dataset Details           |  Value |
| ------------------------- | -----: |
| Original reviews          | 40,432 |
| Cleaned reviews           | 40,412 |
| Duplicate records removed |     20 |
| Product categories        |     10 |
| Dataset columns           |      4 |
| Fake reviews              | 20,197 |
| Real reviews              | 20,215 |

### Dataset Columns

- `category`: Product category.
- `rating`: Product rating (1–5).
- `label`: Review classification (CG / OR).
- `text_`: Actual review content.

**Dataset:** [Fake Reviews Dataset – GitHub](https://github.com/SayamAlt/Fake-Reviews-Detection/blob/main/fake%20reviews%20dataset.csv)

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- NLTK
- Regular Expressions (Regex)
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Matplotlib
- Joblib
- Streamlit
- VS Code

## ⚙️ Project Workflow

1. **Data Collection:** Load the product review dataset.
2. **Data Cleaning:** Remove duplicate records and handle missing values.
3. **Text Preprocessing:** Convert text to lowercase, remove punctuation, numbers and stop words.
4. **Feature Extraction:** Apply TF-IDF with a maximum of 5,000 features.
5. **Model Training:** Train Logistic Regression using an 80:20 train-test split.
6. **Model Evaluation:** Evaluate accuracy, precision, recall, F1-score, confusion matrix and ROC-AUC.
7. **Model Saving:** Save the trained model and TF-IDF vectorizer using Joblib.
8. **Deployment:** Build an interactive Streamlit application for real-time review classification.

## 📈 Model Performance

| Evaluation Metric    | Result |
| -------------------- | -----: |
| Training Accuracy    | 88.77% |
| Testing Accuracy     | 86.60% |
| ROC-AUC Score        |  0.941 |
| Real Review F1-score |   0.87 |
| Fake Review F1-score |   0.86 |

### Confusion Matrix

| Actual / Predicted |  Real |  Fake |
| ------------------ | ----: | ----: |
| Real               | 3,563 |   484 |
| Fake               |   599 | 3,437 |

The model correctly classified 7,000 out of 8,083 test reviews.

## 🔍 Key Insights

- The dataset contains an almost equal distribution of fake and real reviews.
- Fake reviews have an average length of 61.3 words, while real reviews average 73.6 words.
- Average ratings are nearly identical for both classes.
- Review text provides more useful classification signals than ratings alone.
- Logistic Regression achieved 86.60% testing accuracy and a 0.941 ROC-AUC score.

## 🚀 Installation and Setup

### 1. Create a virtual environment (optional)

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the dataset

Download `fake_reviews_dataset.csv` and place it in your project directory.

Update the dataset path inside `Check_daat.py` and `Train.py` if required.

### 4. Check the dataset

```bash
python Check_daat.py
```

### 5. Train the machine learning model

```bash
python Train.py
```

This generates the saved model and TF-IDF vectorizer.

### 6. Run the Streamlit application

```bash
streamlit run App.py
```

The application opens in your browser, where you can enter a product review and check its prediction.

## 📁 Project Structure

```text
fake-review-detection/
│
├── fake_reviews_dataset.csv
├── Check_daat.py
├── Train.py
├── App.py
├── model.pkl
├── tfidf.pkl
├── requirements.txt
└── README.md
```

## 🔮 Future Improvements

- Compare Logistic Regression with Random Forest, Naive Bayes and SVM.
- Implement BERT or other transformer-based models.
- Add hyperparameter tuning and cross-validation.
- Support Hindi, Marathi and other languages.
- Add confidence scores to predictions.
- Implement bulk review detection through CSV uploads.
- Deploy the application online.

## ⚠️ Limitations

- The model uses review text only.
- It primarily detects computer-generated reviews represented in the training dataset.
- It may not reliably detect sophisticated human-written fake reviews.
- It supports English reviews only.
- The application processes one review at a time.

## 👨‍💻 Author

**Vivek Gaund**

B.Sc. Data Science Student

Project: Fake Review Detection Using Machine Learning
