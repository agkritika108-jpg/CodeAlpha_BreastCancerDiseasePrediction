# Breast Cancer Disease Prediction

**CodeAlpha Machine Learning – Task 4**

## Objective
Build a binary classification model to predict whether a breast tumour is benign or malignant from diagnostic measurements. This project uses the Breast Cancer Wisconsin Diagnostic dataset included with scikit-learn.

## Tools
Python, scikit-learn, NumPy, Matplotlib, Joblib.

## Run
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies: `pip install -r requirements.txt`
5. Run: `python main.py`

The dataset is loaded directly from scikit-learn, so no separate dataset download is required. The script trains Logistic Regression, prints accuracy/precision/recall/F1, saves `breast_cancer_model.joblib` and `confusion_matrix.png`, and prints an example prediction.

## Important label detail
In scikit-learn's dataset, target 0 is malignant and target 1 is benign. The printed target names are used to display predictions clearly.

## Model workflow
1. Load the diagnostic dataset.
2. Split into training and test sets using stratification.
3. Standardize features inside a pipeline.
4. Train Logistic Regression.
5. Evaluate using classification metrics and a confusion matrix.
6. Save the trained pipeline.

## GitHub repository name
`CodeAlpha_BreastCancerDiseasePrediction`

## Responsible-use note
This is an educational machine-learning demonstration, not a medical diagnostic tool. It must not be used to make clinical decisions. Real diagnosis requires qualified medical professionals and validated clinical processes.
