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

SMOTE (Synthetic Minority Over-sampling Technique) was applied only to
