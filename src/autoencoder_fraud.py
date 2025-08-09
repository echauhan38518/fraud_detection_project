"""
Fraud Detection using AutoEncoder from PyOD
Author: Enjal Chauhan
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from pyod.models.auto_encoder import AutoEncoder

# Load data creditcard.csv-dowloaded from kaggle
df = pd.read_csv('data/creditcard.csv')
print("Data Loaded. Shape:", df.shape)

# Separate features and labels
X = df.drop(columns=['Class'])
y = df['Class']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#  model the AutoEncoder
clf = AutoEncoder(
    hidden_neuron_list=[32, 16, 16, 32], 
    epoch_num=30, 
    batch_size=128, 
    dropout_rate=0.2, 
    random_state=42
)
clf.fit(X_scaled)

# Predict anomalies
y_test_pred = clf.labels_           # Binary labels (0: normal, 1: outlier)
y_test_scores = clf.decision_scores_  # Raw outlier scores

# print Evaluation
print("\nClassification Report:")
print(classification_report(y, y_test_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y, y_test_pred))

# Visualize Scores and save output screenshot to output_screenshot.png
plt.figure(figsize=(10, 6))
plt.hist(y_test_scores, bins=50, color='blue', alpha=0.7)
plt.title('Histogram of Outlier Scores')
plt.xlabel('Score')
plt.ylabel('Frequency')
plt.grid(True)
plt.savefig('output/output_screenshot.png')
plt.show()