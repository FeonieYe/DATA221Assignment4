from sklearn.datasets import load_breast_cancer
import numpy as np
import pandas as pd

# === Q1 ===
data = load_breast_cancer()
X = data.data
y = data.target
print(" === Q1 Output: === ")
print(f"\nThe shape of X: {X.shape}")
print(f"The shape of y: {y.shape}")

unique, counts = np.unique(y, return_counts=True)
class_distribution = {
    str(name): int(count)
    for name, count in zip(data.target_names, counts)
}

print(f"Class Distribution: {class_distribution}")

# Q1 Discussion:

# 1. This dataset contains 212 malignant samples and 357 benign samples. Although there are slightly more benign samples,
# the ratio is approximately 1:1.7, which is considered as mild imbalance and is acceptable for
# general classification tasks.

# 2. Class balance ensures that the model does not favor the majority class during learning.
# If there is a severe imbalance, the model may achieve high accuracy by simply predicting the majority class,
# but in medical scenarios, this leads to a very high risk of missing diagnoses of the minority class.

# === Q2 ===

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print(" \n=== Q2 Output: === ")
print(f"\nNumber of training set samples: {len(X_train)}")
print(f"Number of testing set samples: {len(X_test)}")

from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(criterion='entropy', random_state=42)
dt_model.fit(X_train, y_train)
from sklearn.metrics import accuracy_score

train_preds = dt_model.predict(X_train)
train_acc = accuracy_score(y_train, train_preds)
test_preds = dt_model.predict(X_test)
test_acc = accuracy_score(y_test, test_preds)

print(f"Training set accuracy: {train_acc:.4f}")
print(f"Testing set accuracy: {test_acc:.4f}")

# Q2 Discussion:

# 1. In the context of decision trees, entropy is a metric for the purity or uncertainty of a dataset.
# It quantifies the degree of mixing among classes in a given node.
# The goal of the algorithm is to select the split that minimizes entropy to the greatest extent,
# ultimately resulting in pure leaf nodes where all samples belong to the same class.


# 2. Based on the results, the training accuracy is 1.0000, while the test accuracy is 0.9123,
# which is significantly lower than the training set accuracy, indicating an overfitting problem.
# This means that the decision tree becomes overly complex and essentially
# "memorizes" the specific noise and details of the training data,
# rather than learning general patterns applicable to new, unseen data.

# === Q3 ===

dt_constrained = DecisionTreeClassifier(criterion='entropy', max_depth=4, random_state=42)
dt_constrained.fit(X_train, y_train)

train_acc_cons = accuracy_score(y_train, dt_constrained.predict(X_train))
test_acc_cons = accuracy_score(y_test, dt_constrained.predict(X_test))
print("\n === Q3 Output: === ")
print(f"\nConstrained Training Accuracy: {train_acc_cons:.4f}")
print(f"Constrained Test Accuracy: {test_acc_cons:.4f}")

importances = dt_constrained.feature_importances_
feature_names = data.feature_names
feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)

print("\nTop 5 Most Important Features:")
print(feature_importance_df.head(5))

# Q3 Discussion:

# 1. Controlling model complexity, i.e., setting `max_depth`, helps mitigate overfitting.
# By preventing decision trees from growing too deep, noise
#or outliers in the training data can be captured. By simplifying the model,
# we sacrifice some training accuracy in exchange for better generalization to unseen data.

# 2. Feature importance helps improve the interpretability of decision trees,
# identifying which specific variables have the greatest impact on the model's decisions.
# In this task, understanding the 5 most important features helps medical experts understand
# which biomarkers best indicate malignancy making the model's logic more transparent and trustworthy.


# === Q4 ===
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

mlp = MLPClassifier(hidden_layer_sizes=(30,), activation='logistic', max_iter=1000, random_state=42)
mlp.fit(X_train_scaled, y_train)

train_acc_nn = accuracy_score(y_train, mlp.predict(X_train_scaled))
test_acc_nn = accuracy_score(y_test, mlp.predict(X_test_scaled))

print("\n === Q4 Output: === ")
print(f"\nNeural Network Training Accuracy: {train_acc_nn:.4f}")
print(f"Neural Network Test Accuracy: {test_acc_nn:.4f}")


# Q5

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


cm_dt = confusion_matrix(y_test, dt_constrained.predict(X_test))
cm_nn = confusion_matrix(y_test, mlp.predict(X_test_scaled))
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay(confusion_matrix=cm_dt, display_labels=data.target_names).plot(ax=axes[0], cmap='Blues')
axes[0].set_title('Constrained Decision Tree')
ConfusionMatrixDisplay(confusion_matrix=cm_nn, display_labels=data.target_names).plot(ax=axes[1], cmap='Greens')
axes[1].set_title('Neural Network')
plt.tight_layout()
plt.show()

print("\n === Q5 Output: === ")
print("\nConfusion Matrix - Decision Tree:")
print(cm_dt)
print("\nConfusion Matrix - Neural Network:")
print(cm_nn)

# Q5 Discussion:

# 1. Based on the confusion matrix, I prefer to use a neural network model for this diagnostic task.
# Neural network models have only 1 false negative, while decision tree models have 3. In medical
# screening, reducing false negatives is crucial to ensuring patients receive the necessary treatment.

# 2. Advantages and Disadvantages:

# Constrained Decision Tree:
# Advantages: High interpretability. It allows us to accurately understand which features
# led to the prediction through a transparent, rule-based structure. e.g., "worst-case radius".
# Disadvantages: It is less flexible than neural networks and struggles to capture complex
# relationships in the dataset, leading to more errors.

# Neural Network:
# Advantages:
# Better predictive performance and higher sensitivity. It effectively models
# non-linear patterns in 30 standardized features.
#Disadvantages:
# It is a "black box" model, meaning it is difficult to explain the biological principles
# behind its specific predictions to patients or doctors.