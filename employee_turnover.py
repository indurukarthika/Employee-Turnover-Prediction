
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# 1. Load Dataset

data = pd.read_csv("employee_turnover.csv")

print(data.head())
print(data.shape)
print(data.info())

# 2. Check Missing Values

print(data.isnull().sum())

# 3. Check Duplicate Values

print("Duplicates:", data.duplicated().sum())

data = data.drop_duplicates()

# 4. Separate Independent and Dependent Variables

x = data.drop("Employee_Turnover", axis=1)
y = data["Employee_Turnover"]

# 5. Check Target Values

print("Unique values:", y.unique())
print(y.value_counts())

# 6. Check Data Types

print(x.dtypes)

# 7. Exploratory Data Analysis

sns.countplot(x=y)
plt.title("Employee Turnover Distribution")
plt.xlabel("Employee Turnover")
plt.ylabel("Count")
plt.show()

# 8. Train-Test Split

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 9. Feature Scaling

sc = StandardScaler()

x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

# 10. Create Logistic Regression Model

model = LogisticRegression()

# 11. Train Model

model.fit(x_train, y_train)

# 12. Make Predictions

y_pred = model.predict(x_test)

print("Predictions:", y_pred)

# 13. Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# 14. Precision

precision = precision_score(y_test, y_pred, zero_division=0)

print("Precision:", precision)

# 15. Recall

recall = recall_score(y_test, y_pred, zero_division=0)

print("Recall:", recall)

# 16. F1 Score

f1 = f1_score(y_test, y_pred, zero_division=0)

print("F1 Score:", f1)

# 17. Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.title("Confusion Matrix")
plt.show()

# 18. Classification Report

print(classification_report(y_test, y_pred, zero_division=0))

# 19. Predict Probabilities

y_prob = model.predict_proba(x_test)[:, 1]

# 20. ROC Curve

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr, label="Logistic Regression")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend()
plt.show()

# 21. AUC Score

auc = roc_auc_score(y_test, y_prob)

print("AUC Score:", auc)

# 22. Final Model Performance

print("\nFinal Model Performance")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("ROC-AUC:", auc)
