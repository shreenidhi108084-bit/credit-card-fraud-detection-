import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay

from imblearn.over_sampling import SMOTE

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("creditcard.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# =========================
# EDA
# =========================
print("\nClass Distribution:")
print(df['Class'].value_counts())

df['Class'].value_counts().plot(kind='bar')
plt.title("Fraud vs Legit Transactions")
plt.show()

plt.hist(df['Amount'], bins=50)
plt.title("Transaction Amount Distribution")
plt.show()

# =========================
# SPLIT DATA
# =========================
X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# FEATURE SCALING
# =========================
scaler = StandardScaler()

X_train['Amount'] = scaler.fit_transform(X_train[['Amount']])
X_test['Amount'] = scaler.transform(X_test[['Amount']])

# =========================
# SMOTE (HANDLE IMBALANCE)
# =========================
smote = SMOTE(random_state=42)

X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(pd.Series(y_train_res).value_counts())

# =========================
# TRAIN MODEL
# =========================
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_res, y_train_res)

# =========================
# PREDICTION
# =========================
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# =========================
# EVALUATION
# =========================
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

roc_score = roc_auc_score(y_test, y_proba)
print("\nROC-AUC Score:", roc_score)

# =========================
# ROC CURVE
# =========================
RocCurveDisplay.from_predictions(y_test, y_proba)
plt.title("ROC Curve - Fraud Detection")
plt.show()

# =========================
# FEATURE IMPORTANCE
# =========================
importances = model.feature_importances_
features = X.columns

feat_imp = pd.Series(importances, index=features).sort_values(ascending=False)[:10]

feat_imp.plot(kind='bar')
plt.title("Top Important Features")
plt.show()


