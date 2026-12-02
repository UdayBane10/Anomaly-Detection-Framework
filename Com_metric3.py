import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split

# Load the labeled dataset
labeled_data = pd.read_csv('D:\\MSc.IT_Part_2\\MSc_Project\\AD_DevOps\\ADDO\\metric_detection_all.csv')
labeled_data['timestamp'] = pd.to_datetime(labeled_data['timestamp'], unit='ms')
labeled_data = labeled_data.sort_values(by='timestamp', ascending=True)
print(labeled_data)

# Visualize the labeled data
plt.figure(figsize=(10, 6))
sns.scatterplot(x='timestamp', y='value', data=labeled_data)
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Timestamp vs. Value')
plt.show()

# Split labeled data into training and test sets
train_data, test_data = train_test_split(labeled_data, test_size=0.2, random_state=42, stratify=labeled_data['label'])

# Train Isolation Forest on the training set (only normal data)
normal_train_data = train_data[train_data['label'] == 0]['value'].values.reshape(-1, 1)

# Train Isolation Forest
iso_forest = IsolationForest(contamination=0.01, random_state=42)
iso_forest.fit(normal_train_data)

# Predict on the test set
test_data['predicted_label'] = iso_forest.predict(test_data['value'].values.reshape(-1, 1))
test_data['predicted_label'] = test_data['predicted_label'].apply(lambda x: 1 if x == -1 else 0)
print(test_data)

# Calculate metrics on the test set
true_labels_test = test_data['label'].values
print(true_labels_test)
predicted_labels_test = test_data['predicted_label'].values
print(predicted_labels_test)

accuracy = accuracy_score(true_labels_test, predicted_labels_test)
precision = precision_score(true_labels_test, predicted_labels_test)
recall = recall_score(true_labels_test, predicted_labels_test)
conf_matrix = confusion_matrix(true_labels_test, predicted_labels_test)

print("Test Data Metrics:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("Confusion Matrix:")
print(conf_matrix)

# Visualize the results on the test dataset
plt.figure(figsize=(10, 6))
plt.plot(test_data['timestamp'], test_data['value'], color='blue', label='Normal Data')
plt.scatter(test_data[test_data['predicted_label'] == 1]['timestamp'], test_data[test_data['predicted_label'] == 1]['value'], color='red', label='Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection on Test Data Using Isolation Forest')
plt.legend()
plt.grid(True)
plt.show()

# Load the new dataset
new_data = pd.read_csv('D:\\MSc.IT_Part_2\\MSc_Project\\AD_DevOps\\ADDO\\ADDO_PY\\changepoint_data_0_from2019-01-01to2019-01-31_7848.csv')
new_data['timestamp'] = pd.to_datetime(new_data['timestamp'], unit='ms')

# Predict anomalies in the new dataset
new_data['predicted_label'] = iso_forest.predict(new_data['value'].values.reshape(-1, 1))
new_data['predicted_label'] = new_data['predicted_label'].apply(lambda x: 1 if x == -1 else 0)

# Visualize the results on the new dataset
plt.figure(figsize=(10, 6))
plt.plot(new_data['timestamp'], new_data['value'], color='blue', label='Normal Data')
plt.scatter(new_data[new_data['predicted_label'] == 1]['timestamp'], new_data[new_data['predicted_label'] == 1]['value'], color='red', label='Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection on New Data Using Isolation Forest')
plt.legend()
plt.grid(True)
plt.show()
