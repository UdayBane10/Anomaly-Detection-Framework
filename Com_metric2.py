import pandas as pd
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import time

# Load the labeled dataset
labeled_data = pd.read_csv('D:\MSc.IT_Part_2\MSc_Project\AD_DevOps\ADDO\ADDO_PY\changepoint_data_0_from2018-12-19to2019-01-31_8259.csv')
print(labeled_data)

class_counts = labeled_data['label'].value_counts()
print("Class distribution:\n", class_counts)

# Split labeled data into training and test sets
train_data, test_data = train_test_split(labeled_data, test_size=0.2, random_state=42)# stratify=labeled_data['label']
print(train_data)

# Train One-Class SVM on the training set (only normal data)
normal_train_data = train_data[train_data['label'] == 0]['value'].values.reshape(-1, 1)
print(normal_train_data)

# Measure the time taken to fit the model
start_time = time.time()

# Train One-Class SVM
oc_svm = OneClassSVM(kernel='rbf', gamma='auto', nu=0.5)
oc_svm.fit(normal_train_data)

end_time = time.time()
training_time = end_time - start_time
print(f"Time taken to train One-Class SVM: {training_time:.2f} seconds")

# Predict on the test set
test_data['predicted_label'] = oc_svm.predict(test_data['value'].values.reshape(-1, 1))
test_data['predicted_label'] = test_data['predicted_label'].apply(lambda x: 1 if x == -1 else 0)

# Calculate metrics on the test set
true_labels_test = test_data['label'].values
predicted_labels_test = test_data['predicted_label'].values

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
plt.title('Anomaly Detection on Test Data Using One-Class SVM')
plt.legend()
plt.grid(True)
plt.show()

# Load the new dataset
new_data = pd.read_csv('D:\MSc.IT_Part_2\MSc_Project\AD_DevOps\ADDO\ADDO_PY\changepoint_data_0_from2019-01-01to2019-01-31_7848.csv')

# Predict anomalies in the new dataset
new_data['predicted_label'] = oc_svm.predict(new_data['value'].values.reshape(-1, 1))
new_data['predicted_label'] = new_data['predicted_label'].apply(lambda x: 1 if x == -1 else 0)

# Visualize the results on the new dataset
plt.figure(figsize=(10, 6))
plt.plot(new_data['timestamp'], new_data['value'], color='blue', label='Normal Data')
plt.scatter(new_data[new_data['predicted_label'] == 1]['timestamp'], new_data[new_data['predicted_label'] == 1]['value'], color='red', label='Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection on New Data Using One-Class SVM')
plt.legend()
plt.grid(True)
plt.show()
