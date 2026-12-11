# CodeAlpha Task 4: Breast Cancer Disease Prediction
# Run: python main.py

import joblib
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay, confusion_matrix
)

# 1. Load the built-in Breast Cancer Wisconsin Diagnostic dataset
data = load_breast_cancer()
X, y = data.data, data.target
# Dataset target: 0 = malignant, 1 = benign

# 2. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Build a pipeline: scaling followed by Logistic Regression
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000, random_state=42))
])

# 4. Train and predict
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 5. Evaluate the model
print("Breast Cancer Prediction - Test Results")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1-score : {f1_score(y_test, y_pred):.4f}")
print("\\nClassification report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# 6. Save the model and confusion matrix
joblib.dump(model, "breast_cancer_model.joblib")
ConfusionMatrixDisplay(
    confusion_matrix(y_test, y_pred),
    display_labels=data.target_names
).plot(cmap="Blues")
plt.title("Breast Cancer Prediction - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# 7. Demonstrate a prediction for one held-out sample
sample = X_test[0].reshape(1, -1)
predicted_class = model.predict(sample)[0]
print("\\nExample prediction:", data.target_names[predicted_class])
print("Actual class       :", data.target_names[y_test[0]])

print("\\nFeature names are available in the dataset as:")
print(", ".join(data.feature_names[:8]), "...")
