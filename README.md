# Bank Marketing: Noisy Data Classification

A machine learning project exploring how data preprocessing, feature selection, and ensemble learning can improve classification on the Bank Marketing dataset.

## Project Overview

The objective is to predict whether a bank customer will subscribe to a term deposit (`yes` or `no`) using customer information and campaign-related features.

This project compares five machine learning approaches:
- Decision Tree
- Gaussian Naive Bayes
- Linear Support Vector Machine (SVM)
- Bagging
- AdaBoost

**Notebook:** [assignment-ucibank.ipynb](./assignment-ucibank.ipynb)

## Dataset

- **Dataset:** UCI Bank Marketing
- **Source:** OpenML
- **Records:** 45,211
- **Target variable:** `y`
- **Task:** Binary classification

The dataset is loaded directly using Scikit-learn's `fetch_openml()`, so no manual CSV upload is required.

## Methodology

### 1. Data Preprocessing

The following preprocessing steps are performed:

- Train-test split (80% training and 20% testing).
- Stratified sampling to preserve class distribution.
- Median imputation for numerical features.
- Most-frequent imputation for categorical features.
- RobustScaler to reduce the influence of extreme numerical values.
- OneHotEncoder for categorical variables.
- Removal of the `duration` feature to prevent target leakage.
- Conversion of the `pdays` sentinel value into a binary `was_contacted` feature.

### 2. Feature Selection

Feature selection is performed using:

- SelectFromModel
- RandomForestClassifier
- 50 estimators

This method identifies important features and removes less informative variables before classification.

### 3. Model Development

The following classifiers are implemented:

| Algorithm | Configuration |
|---|---|
| Decision Tree | max_depth=5, ccp_alpha=0.001 |
| Naive Bayes | GaussianNB |
| SVM | LinearSVC, C=1.0 |
| Bagging | 50 estimators |
| AdaBoost | 50 estimators, learning_rate=0.5 |

Class weighting is used in selected models to address class imbalance.

### 4. Cross-Validation

Stratified 5-fold cross-validation is used to evaluate model performance on the training data.

The preprocessing and feature selection steps are included inside Scikit-learn pipelines to reduce data leakage during cross-validation.

### 5. Model Evaluation

The final models are evaluated using an independent test set.

Evaluation metrics include:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

These metrics help assess both overall classification performance and the identification of customers who actually subscribe to a term deposit.

## Results

The following are the previously reported results. They should be reproduced by executing the notebook before being treated as verified experimental results.

| Model | CV Accuracy | Test Accuracy |
|---|---:|---:|
| Decision Tree | 79.4% | 80% |
| Naive Bayes | 88.3% | 88% |
| Linear SVM | 82.8% | 83% |
| Bagging | 80.7% | 82% |
| AdaBoost | 88.7% | 89% |

### Observations

- AdaBoost achieved the highest reported test accuracy.
- Naive Bayes also demonstrated strong classification accuracy.
- Bagging provided an improvement over the reported single Decision Tree result.
- Accuracy alone is not sufficient because the dataset contains imbalanced target classes. Precision, recall and F1-score are also important.

## Handling Noisy Data and Overfitting

Several techniques are used to reduce the effect of noisy observations:

- RobustScaler reduces sensitivity to extreme numerical values.
- Decision Tree pruning controls model complexity.
- SVM regularisation helps prevent excessive influence from individual observations.
- Random Forest-based feature selection reduces less informative features.
- Bagging combines multiple estimators to reduce prediction variance.
- Shallow AdaBoost estimators limit individual tree complexity.

## Installation and Execution

### Requirements

Python 3.9 or later is recommended.

Install the required libraries:

```bash
pip install numpy pandas matplotlib scikit-learn
```

### Run in Google Colab

1. Open the notebook from this repository.
2. Upload it to Google Colab or select Open in Colab.
3. Run all cells sequentially.
4. Review the classification reports and confusion matrices.

### Run Locally

Clone the repository:

```bash
git clone https://github.com/imad-ud-din31/noisy-data-classification.git
cd noisy-data-classification
```

Install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook assignment-ucibank.ipynb
```

An internet connection is required to retrieve the dataset from OpenML.

## Repository Structure

```text
noisy-data-classification/
│
├── README.md
└── assignment-ucibank.ipynb
```

## Limitations and Future Improvements

- Compare models using macro F1-score and minority-class recall during cross-validation.
- Explore different class imbalance handling techniques.
- Perform hyperparameter tuning.
- Investigate feature importance and model interpretability.
- Reproduce and save experimental results directly in the notebook.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Dataset Acknowledgement

The project uses the Bank Marketing dataset from the UCI Machine Learning Repository, accessed through OpenML.

---

**Project:** Noisy Data Classification  
**Repository:** imad-ud-din31/noisy-data-classification
