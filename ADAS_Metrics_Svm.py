import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler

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
train_data, test_data = train_test_split(labeled_data, test_size=0.3, random_state=0)

# Balance the training data using RandomUnderSampler
rus = RandomUnderSampler(random_state=42)
train_data_resampled, train_labels_resampled = rus.fit_resample(train_data[['value']], train_data['label'])

# Train One-Class SVM on the training set (only normal data)
normal_train_data = train_data_resampled[train_labels_resampled == 0].values.reshape(-1, 1)
#normal_train_data = train_data[train_data['label'] == 0]['value'].values.reshape(-1, 1)
model = OneClassSVM(nu=0.0034)
model.fit(normal_train_data)

# Predict on the test set
test_data['scores'] = model.decision_function(test_data[['value']])
test_data['predicted_label'] = model.predict(test_data[['value']])
test_data['predicted_label'] = test_data['predicted_label'].apply(lambda x: 1 if x == -1 else 0)
test_data['scores_anomaly'] = test_data['scores'].apply(lambda x: 1 if x > 0.22 else 0)
test_data['combined_anomaly'] = test_data['predicted_label'] | test_data['scores_anomaly']

# Calculate metrics on the test set
true_labels_test = test_data['label'].values
predicted_labels_test = test_data['combined_anomaly'].values
#predicted_labels_test = test_data['predicted_label'].values

accuracy = accuracy_score(true_labels_test, predicted_labels_test)
precision = precision_score(true_labels_test, predicted_labels_test)
recall = recall_score(true_labels_test, predicted_labels_test)
conf_matrix = confusion_matrix(true_labels_test, predicted_labels_test)
class_report = classification_report(true_labels_test, predicted_labels_test)

print(test_data)
#test_data.to_csv('Metrics_Svm.csv', index=False)

print("Test Data Metrics:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("Confusion Matrix:")
print(conf_matrix)
print("\nClassification Report:")
print(class_report)

# Visualize the results on the test dataset
plt.figure(figsize=(14, 8))
plt.scatter(test_data['timestamp'], test_data['value'], color='blue', label='Normal Data')
detected_anomalies = test_data[test_data['combined_anomaly'] == 1]
plt.scatter(detected_anomalies['timestamp'], detected_anomalies['value'], color='red', label='Detected Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection on Test Data Using One-Class SVM')
plt.legend()
plt.grid(True)
plt.show()

plt.hist(test_data['scores'], bins=50)
plt.show()

plt.figure(figsize=(14, 8))
plt.scatter(test_data['timestamp'], test_data['value'], color='blue', label='Normal Data')
actual_anomalies = test_data[test_data['label'] == 1]
plt.scatter(actual_anomalies['timestamp'], actual_anomalies['value'], color='green', marker='x', label='Actual Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection on Test Data Using One-Class SVM')
plt.legend()
plt.grid(True)
plt.show()

# Visualize the anomalies using Seaborn
plt.figure(figsize=(10, 6))
sns.scatterplot(x='timestamp', y='value', data=test_data, color='blue', label='Normal Data')
sns.scatterplot(x=test_data[test_data['combined_anomaly'] == 1]['timestamp'], y=test_data[test_data['combined_anomaly'] == 1]['value'], color='red', label='Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection Using One-Class SVM')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(14, 8))
plt.scatter(test_data['timestamp'], test_data['value'], color='blue', label='Normal Data')
# Highlight anomalies detected by Isolation Forest
detected_anomalies = test_data[test_data['combined_anomaly'] == 1]
plt.scatter(detected_anomalies['timestamp'], detected_anomalies['value'], color='red', label='Detected Anomalies')
# Highlight actual anomalies based on labels
actual_anomalies = test_data[test_data['label'] == 1]
plt.scatter(actual_anomalies['timestamp'], actual_anomalies['value'], color='green', marker='x', label='Actual Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection on Test Data Using Isolation Forest')
plt.legend()
plt.grid(True)
plt.show()
