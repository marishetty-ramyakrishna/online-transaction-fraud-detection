# Intelligent Online Transaction Fraud Detection Using Artificial Neural Networks

## Project Overview

Online transaction fraud is a major challenge in digital payment systems. Detecting fraudulent transactions is difficult because genuine transactions are much higher in number than fraudulent transactions.

This project focuses on building an Artificial Neural Network (ANN) model to identify potentially fraudulent online transactions. It covers data exploration, feature engineering, data preprocessing, handling class imbalance, hyperparameter optimization, model evaluation, and deployment using Streamlit.

## Problem Statement

The objective is to classify online transactions as genuine or fraudulent based on transaction-related features.

Since fraudulent transactions represent only a small percentage of the dataset, the project focuses on improving fraud detection while maintaining a balance between precision and recall.

## Dataset Information

- **Dataset:** IEEE-CIS Fraud Detection
- **File Used:** `train_transaction.csv`
- **Total Transactions:** 590,540
- **Input Features:** 393
- **Target Column:** `isFraud`

**Target variable:**

- `0` – Genuine transaction
- `1` – Fraudulent transaction

The original dataset is not included in this repository because of its large file size.

## Project Workflow

### Data Exploration and Feature Engineering

- Explored the dataset structure, columns, and data types.
- Analyzed missing values and duplicate records.
- Examined the distribution of genuine and fraudulent transactions.
- Created a new feature called `TransactionDay` using `TransactionDT`.
- Separated input features and target variable.

### Data Preprocessing

- Split the dataset into training, validation, and testing sets using stratified sampling.
- Handled missing numerical values using median imputation.
- Applied MinMaxScaler to numerical features.
- Handled missing categorical values using constant imputation.
- Applied OneHotEncoder to categorical features.
- Combined preprocessing steps using ColumnTransformer.

### Handling Class Imbalance

The dataset is highly imbalanced, with significantly fewer fraudulent transactions than genuine transactions.

SMOTE (Synthetic Minority Over-sampling Technique) was applied only to the training data to handle class imbalance. Validation and testing datasets were kept unchanged to ensure fair model evaluation.

### Artificial Neural Network (ANN)

Developed an ANN model using TensorFlow and Keras.

The model architecture includes:

- Dense layers
- ReLU activation function
- Batch Normalization
- Dropout
- L1 and L2 regularization
- Adam optimizer
- Sigmoid output layer

Early Stopping was used to monitor validation recall and prevent unnecessary training.

### Hyperparameter Optimization

Optuna was used to find suitable hyperparameters for the ANN model.

The parameters tuned include:

- Learning rate
- Number of hidden layers
- Number of neurons
- Activation function
- Optimizer
- Batch size
- Dropout rate
- L1 and L2 regularization

### Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- PR-AUC

A classification threshold of 0.7 was selected based on validation-set threshold evaluation.

## Model Performance

The following results were obtained on the test dataset using a classification threshold of 0.7.

| Metric | Score |
|---|---:|
| Accuracy | 95% |
| Fraud Precision | 39% |
| Fraud Recall | 56% |
| Fraud F1-score | 46% |
| ROC-AUC | 0.888 |

The model identifies potentially fraudulent transactions. Fraud predictions should be treated as alerts for further investigation rather than confirmed fraud cases.

## Streamlit Application

A Streamlit application was developed to demonstrate the trained ANN model.

**Application features:**

- Upload transaction data through a CSV file.
- Apply the saved preprocessing pipeline.
- Predict genuine and potentially fraudulent transactions.
- Display total transactions, fraud predictions, and genuine predictions.
- View prediction results in a table.
- Download prediction results as a CSV file.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)
- TensorFlow
- Keras
- Optuna
- Streamlit
- Joblib
- Jupyter Notebook

## Project Structure

```text
online-transaction-fraud-detection/
│
├── app.py
├── requirements.txt
├── .gitignore
├── model.keras
├── preprocessor.pkl
├── Intelligent Online Transaction Fraud Detection
│   Using Artificial Neural Networks.ipynb
└── README.md
```

## How to Run the Project

**Clone the repository:**

```bash
git clone https://github.com/marishetty-ramyakrishna/online-transaction-fraud-detection.git
```

**Navigate to the project directory:**

```bash
cd online-transaction-fraud-detection
```

**Install the required packages:**

```bash
pip install -r requirements.txt
```

**Run the Streamlit application:**

```bash
streamlit run app.py
```

Upload a CSV file containing the required transaction features to generate predictions.

## Live Demo

The application is deployed using Streamlit Community Cloud.

**Live App:** [Click here to try the application](https://online-transaction-fraud-detection-cxuzxxcdmjvlmtf8ruwm79.streamlit.app/)

Upload a transaction CSV file to get fraud predictions and download the prediction results.

## Note

The trained ANN model and preprocessing pipeline are included in this repository. The original training dataset is excluded because of its large file size.

This project was developed to explore fraud detection using Artificial Neural Networks and demonstrate the complete machine learning workflow, from data preprocessing to deployment.
