from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (f1_score, accuracy_score, recall_score,
                             precision_score, roc_auc_score, confusion_matrix,
                             roc_curve)
import matplotlib.pyplot as plt

# data
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=43)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

classifier = LogisticRegression()
classifier.fit(X_train_scaled, y_train)

# Question 1: predictions
y_pred_train = classifier.predict(X_train_scaled)
y_pred_test = classifier.predict(X_test_scaled)
print("10 first values Train:", y_pred_train[:10])
print("10 first values Test:", y_pred_test[:10])

# Question 2: metrics
y_proba_train = classifier.predict_proba(X_train_scaled)[:, 1]
y_proba_test = classifier.predict_proba(X_test_scaled)[:, 1]

print("\nF1 on the train set: ", f1_score(y_train, y_pred_train))
print("Accuracy on the train set: ", accuracy_score(y_train, y_pred_train))
print("Recall on the train set: ", recall_score(y_train, y_pred_train))
print("Precision on the train set: ", precision_score(y_train, y_pred_train))
print("ROC_AUC on the train set: ", roc_auc_score(y_train, y_proba_train))

print("\nF1 on the test set: ", f1_score(y_test, y_pred_test))
print("Accuracy on the test set: ", accuracy_score(y_test, y_pred_test))
print("Recall on the test set: ", recall_score(y_test, y_pred_test))
print("Precision on the test set: ", precision_score(y_test, y_pred_test))
print("ROC_AUC on the test set: ", roc_auc_score(y_test, y_proba_test))

print("\nConfusion matrix on test set:")
print(confusion_matrix(y_test, y_pred_test))

# Question 3: ROC AUC plot
fpr, tpr, _ = roc_curve(y_test, y_proba_test)
auc = roc_auc_score(y_test, y_proba_test)

plt.figure()
plt.plot(fpr, tpr, label=f"ROC AUC = {auc:.2f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC AUC Curve")
plt.legend()
plt.savefig("w2_day4_ex4_q3.png")
plt.show()
print("Plot saved as w2_day4_ex4_q3.png")
