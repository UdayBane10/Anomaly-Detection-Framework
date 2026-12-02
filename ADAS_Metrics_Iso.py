import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler

'''
from influxdb_client import InfluxDBClient
import pandas as pd

# Define your InfluxDB connection parameters
url = "http://localhost:8086"  # Replace with your InfluxDB instance URL
token = "afF7MzByDhoOgVtE9oYl07eBWOB61ccRd7almO8wwsfBWd8U-NlqQvpIbMgbC1duLjSl3f3XmwkK8vxoYixdcg=="  # Replace with your InfluxDB token
org = "Prac"               # Replace with your InfluxDB organization
bucket = "try"         # Replace with your InfluxDB bucket

# Initialize the InfluxDB client
client = InfluxDBClient(url=url, token=token, org=org)

# Define your query
query = #'''
#from(bucket: "try")
#  |> range(start: 2019-01-01T00:00:00Z, stop: 2021-12-31T23:59:59Z)
#  |> filter(fn: (r) => r["_measurement"] == "changepoint_data")
'''

# Execute the query
query_api = client.query_api()
result = query_api.query(org=org, query=query)

# Process the results into a Pandas DataFrame
records = []
for table in result:
    for record in table.records:
        records.append((record.get_time(), record.get_measurement(), record.get_field(), record.get_value()))

df = pd.DataFrame(records, columns=['time', 'measurement', 'field', 'value'])

# Display the DataFrame
print(df)

# Close the InfluxDB client
client.close()
'''

# Load the dataset
labeled_data = pd.read_csv('D:\\MSc.IT_Part_2\\MSc_Project\\AD_DevOps\\ADDO\\metric_detection_all.csv')
labeled_data['timestamp'] = pd.to_datetime(labeled_data['timestamp'], unit='ms')
labeled_data = labeled_data.sort_values(by='timestamp', ascending=True)
print(labeled_data)
print(labeled_data.dtypes)

# Visualize the labeled data
plt.figure(figsize=(10, 6))
sns.scatterplot(x='timestamp', y='value', data=labeled_data)
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Timestamp vs. Value')
plt.show()

plt.figure(figsize=(10, 6))
plt.scatter(x='timestamp', y='value', data=labeled_data,label='Normal Data')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Timestamp vs. Value')
plt.legend()
plt.grid(True)
plt.show()

#go implementation
fig = go.Figure()
fig.add_trace(go.Scatter(x=labeled_data['timestamp'], y=labeled_data['value'], name='Data'))
fig.update_layout(showlegend=True, title='Dataset')
fig.show()

#plt.scatter(labeled_data['timestamp'],labeled_data['value'])
# Split data into training and test sets
train_data, test_data = train_test_split(labeled_data, test_size=0.2, random_state=0)#,stratify=labeled_data['label'])
print("Training Data:")
print(train_data)
print("Testing Data:")
print(test_data)


# Train Isolation Forest on the training set on only normal data
normal_train_data = train_data[train_data['label'] == 0]['value'].values.reshape(-1, 1)

# Train Isolation Forest
iso_forest = IsolationForest(contamination=0.005, random_state=42)
iso_forest.fit(normal_train_data)

test_data['scores']=iso_forest.decision_function(test_data[['value']])
print(test_data['scores'])

# Predict on the test set
test_data['predicted_label'] = iso_forest.predict(test_data[['value']])#.values.reshape(-1, 1))
test_data['predicted_label'] = test_data['predicted_label'].apply(lambda x: 1 if x == -1 else 0)
test_data['scores_anomaly'] = test_data['scores'].apply(lambda x: 1 if x > 0.5 else 0)
print(test_data['scores_anomaly'] == 1)

test_data['combined_anomaly'] = test_data['predicted_label'] | test_data['scores_anomaly']

#test_data['combined_anomaly'] = np.where(test_data['scores'] > 0.2, 1, 0) | np.where(test_data['predicted_label'] == -1, 1, 0)

print("Testing Data:")
print(test_data)

#convert into csv file
#test_data.to_csv('Metrics_Iso.csv', index=False)

# Calculate metrics on the test set
true_labels_test = test_data['label'].values
print("Actual labels test:",true_labels_test)
predicted_labels_test = test_data['combined_anomaly'].values
print("Predicted labels test:",predicted_labels_test)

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


plt.figure(figsize=(14, 8))
plt.scatter(test_data['timestamp'], test_data['value'], color='blue', label='Normal Data')
detected_anomalies = test_data[test_data['combined_anomaly'] == 1]
plt.scatter(detected_anomalies['timestamp'], detected_anomalies['value'], color='red', label='Detected Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection on Test Data Using Isolation Forest')
plt.legend()
plt.grid(True)
plt.show()

plt.hist(test_data['scores'],bins=50)
plt.show()

#from adtk.visualization import plot
#plot(labeled_data)

plt.figure(figsize=(14, 8))
plt.scatter(test_data['timestamp'], test_data['value'], color='blue', label='Normal Data')
actual_anomalies = test_data[test_data['label'] == 1]
plt.scatter(actual_anomalies['timestamp'], actual_anomalies['value'], color='green', marker='x', label='Actual Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection on Test Data Using Isolation Forest')
plt.legend()
plt.grid(True)
plt.show()

# Visualize the anomalies using Seaborn
plt.figure(figsize=(10, 6))
sns.scatterplot(x='timestamp', y='value', data=test_data, color='blue', label='Normal Data')
sns.scatterplot(x=test_data[test_data['combined_anomaly'] == 1]['timestamp'], y=test_data[test_data['combined_anomaly'] == 1]['value'], color='red', label='Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection Using Isolation Forest')
plt.legend()
plt.grid(True)
plt.show()

# Visualize the results on the test dataset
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



