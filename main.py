import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt

df = pd.read_csv('creditcard.csv')

print(df['Class'].value_counts(normalize=True))

# Preprocess the data
scaler = StandardScaler()
df[['ScaledAmount', 'ScaledTime']] = scaler.fit_transform(df[['Amount', 'Time']])
df = df.drop(['Amount', 'Time'], axis=1)

X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pos_weight = y_train.value_counts()[0] / y_train.value_counts()[1]
model = XGBClassifier(scale_pos_weight=pos_weight, use_label_code=False, eval_metric='auc', random_state=42, use_label_encoder=False)
model.fit(X_train, y_train)

prediction = model.predict(X_test)
print(f'XGBoost - {classification_report(y_test, prediction)}')
print(f'Confusion Matrix - {confusion_matrix(y_test, prediction)}')

plt.figure(figsize=(10 ,6))
plt.plot(y_test, prediction, color='blue', alpha=0.5)
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Credit Card Fraud Detection System')
fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:,1])
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}'); plt.legend(); plt.show()
plt.show()












