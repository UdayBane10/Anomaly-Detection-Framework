import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('D:\MSc.IT_Part_2\MSc_Project\AD_DevOps\ADDO\ADDO_PY\log_all.csv')
print(df)

# Fill NaN values in the 'message' column with an empty string
df['message'] = df['message'].fillna('')

# Ensure 'datetime' column is treated as datetime
df['datetime'] = pd.to_datetime(df['datetime'])

# Create a label for actual anomalies
df['actual_anomaly'] = df['message'].apply(lambda x: '[memory_anomalies]' in x)

# Vectorize log messages using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)  # Adjust max_features based on your dataset size
tfidf_matrix = vectorizer.fit_transform(df['message'])

print(df)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(tfidf_matrix, df['actual_anomaly'], test_size=0.5, random_state=42, stratify=df['actual_anomaly'])

# Train One-Class SVM
nu_rate = 0.2  # Adjust this parameter based on your dataset
svm = OneClassSVM(kernel='rbf', nu=nu_rate, gamma='scale')
svm.fit(X_train)

# Predict on the test set
test_data = pd.DataFrame({'actual_anomaly': y_test})
test_data['scores'] = svm.decision_function(X_test)
test_data['predicted_label'] = svm.predict(X_test)
test_data['predicted_label'] = test_data['predicted_label'].apply(lambda x: 1 if x == -1 else 0)

# Calculate metrics
true_labels_test = test_data['actual_anomaly'].values
predicted_labels_test = test_data['predicted_label'].values

accuracy = accuracy_score(true_labels_test, predicted_labels_test)
precision = precision_score(true_labels_test, predicted_labels_test)
recall = recall_score(true_labels_test, predicted_labels_test)
conf_matrix = confusion_matrix(true_labels_test, predicted_labels_test)
class_report = classification_report(true_labels_test, predicted_labels_test)

print("Test Data Metrics:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("Confusion Matrix:")
print(conf_matrix)
print("\nClassification Report:")
print(class_report)

# Merge test data with original DataFrame for plotting
df_test = df.iloc[test_data.index].copy()
df_test['predicted_label'] = test_data['predicted_label'].values
df_test['actual_anomaly'] = test_data['actual_anomaly'].values


# Visualize the anomalies detected by the model
plt.figure(figsize=(14, 8))
plt.scatter(df_test['datetime'], [1] * len(df_test), color='blue', label='Normal Data')
detected_anomalies = df_test[df_test['predicted_label'] == 1]
plt.scatter(detected_anomalies['datetime'], [1] * len(detected_anomalies), color='red', label='Detected Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Detected Anomalies vs Normal Data')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(14, 8))
# Plot actual values
plt.plot(df_test.index, df_test['actual_anomaly'], label='Actual', color='blue')
# Plot predicted values
plt.plot(df_test.index, df_test['predicted_label'], label='Predicted', color='orange')
# Highlight anomalies
anomalies = df_test[df_test['predicted_label'] == 1]
plt.scatter(anomalies.index, anomalies['actual_anomaly'], color='red', label='Anomalies', zorder=5)
# Add labels and legend
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Actual vs Predicted Values with Anomalies')
plt.legend()
plt.grid(True)

# Rotate x-axis labels for better readability
plt.xticks(rotation=45)

plt.show()


# Visualize the actual anomalies
plt.figure(figsize=(14, 8))
normal_data = df_test[df_test['actual_anomaly'] == 0]
plt.scatter(normal_data['datetime'], [1] * len(normal_data), color='blue', label='Normal Data')
actual_anomalies = df_test[df_test['actual_anomaly'] == 1]
plt.scatter(actual_anomalies['datetime'], [1] * len(actual_anomalies), color='green', marker='x', label='Actual Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Actual Anomaly')
plt.title('Actual Anomalies vs Normal Data')
plt.legend()
plt.grid(True)
plt.show()

# Visualize both predicted and actual anomalies on the same plot
plt.figure(figsize=(14, 8))
plt.scatter(df_test['datetime'], [1] * len(df_test), color='blue', label='Normal Data')
plt.scatter(detected_anomalies['datetime'], [1] * len(detected_anomalies), color='red', label='Detected Anomalies')
plt.scatter(actual_anomalies['datetime'], [1] * len(actual_anomalies), color='green', marker='x', label='Actual Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Anomaly')
plt.title('Predicted vs Actual Anomalies on Normal Data')
plt.legend()
plt.grid(True)
plt.show()

service_counts = df['service'].value_counts()
plt.figure(figsize=(10, 6))
plt.pie(service_counts, labels=service_counts.index, autopct='%1.1f%%', startangle=140)
plt.title('Distribution of Different Services')
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
plt.show()

# Generate pie chart for the distribution of actual anomalies across different services
anomaly_service_counts = df[df['actual_anomaly'] == True]['service'].value_counts()
plt.figure(figsize=(10, 6))
plt.pie(anomaly_service_counts, labels=anomaly_service_counts.index, autopct='%1.1f%%', startangle=140)
plt.title('Distribution of Actual Anomalies Across Different Services')
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
plt.show()

predicted_anomaly_service_counts = df_test[df_test['predicted_label'] == 1]['service'].value_counts()
plt.figure(figsize=(10, 6))
plt.pie(predicted_anomaly_service_counts, labels=predicted_anomaly_service_counts.index, autopct='%1.1f%%', startangle=140)
plt.title('Distribution of Predicted Anomalies Across Different Services')
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
plt.show()


df.to_csv('Log_Svm.csv', index=False)
df_test.to_csv('Log_Svm_test.csv', index=False)