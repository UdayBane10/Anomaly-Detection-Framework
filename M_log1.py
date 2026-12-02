import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import re
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

df = pd.read_csv('D:\MSc.IT_Part_2\MSc_Project\AD_DevOps\ADDO\ADDO_PY\log_all.csv')
print(df)

# Fill NaN values in the 'message' column with an empty string
df['message'] = df['message'].fillna('')

# Create the anomaly column
df['anomaly'] = df['message'].apply(lambda x: 1 if '[memory_anomalies]' in x else 0)

# Convert the datetime column to a timestamp
#df['timestamp'] = pd.to_datetime(df['datetime']).astype(int) / 10**9  # Convert to seconds since epoch
def extract_datetime(message):
    # Search for the date and time pattern
    match = re.search(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})', message)
    if match:
        return match.group(1).split()
    return None, None

# Apply the function to extract date and time
df['extracted_date'], df['extracted_time'] = zip(*df['message'].apply(extract_datetime))

# Convert the extracted date and time to datetime format for further processing
df['extracted_datetime'] = pd.to_datetime(df['extracted_date'] + ' ' + df['extracted_time'], errors='coerce')

# Drop the Unnamed: 0 column if it is not needed
df = df.drop(columns=['Unnamed: 0'])

# Display the DataFrame
print(df)
print(df['anomaly'])

print(df.info)
# Extract features and target
X = df[['extracted_datetime']]
y = df['anomaly']

# Convert datetime to numerical representation
#X['datetime'] = pd.to_datetime(X['datetime']).apply(lambda x: x.toordinal())

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

# Train Isolation Forest
isolation_forest = IsolationForest(contamination=0.1,random_state=42)
isolation_forest.fit(X_train)

# Predict outliers on the testing set
outliers = isolation_forest.predict(X_test)

# Filter anomalies in the testing set
predicted_anomalies = X_test[outliers == -1]#.values
actual_anomalies = X_test[y_test == 1]#.values

accuracy = accuracy_score(y_test, outliers == -1)
precision = precision_score(y_test, outliers == -1)
recall = recall_score(y_test, outliers == -1)
conf_matrix = confusion_matrix(y_test, outliers == -1)
class_report = classification_report(y_test, outliers == -1)

print("Test Data Metrics:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("Confusion Matrix:")
print(conf_matrix)
print("\nClassification Report:")
print(class_report)

# Visualize anomalies
plt.figure(figsize=(10, 6))
plt.scatter(X_test.index, X_test['extracted_datetime'], color='blue', label='Normal Data')
plt.scatter(predicted_anomalies.index, predicted_anomalies['extracted_datetime'], color='red', label='Predicted Anomalies')
plt.xlabel('Index')
plt.ylabel('extracted_datetime')
plt.title('Anomaly Detection Results')
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))
plt.scatter(X_test.index, X_test['extracted_datetime'], color='blue', label='Normal Data')
plt.scatter(actual_anomalies.index, actual_anomalies['extracted_datetime'], color='green', label='Actual Anomalies')
plt.xlabel('Index')
plt.ylabel('extracted_datetime')
plt.title('Anomaly Detection Results')
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))
plt.scatter(X_test.index, X_test['extracted_datetime'], color='blue', label='Normal Data')
plt.scatter(predicted_anomalies.index, predicted_anomalies['extracted_datetime'], color='red', label='Predicted Anomalies')
plt.scatter(actual_anomalies.index, actual_anomalies['extracted_datetime'], color='green', label='Actual Anomalies')
plt.xlabel('Index')
plt.ylabel('extracted_datetime')
plt.title('Anomaly Detection Results')
plt.legend()
plt.show()
