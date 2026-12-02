import pandas as pd
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import TruncatedSVD
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest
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

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(tfidf_matrix, df['actual_anomaly'], test_size=0.5, random_state=42, stratify=df['actual_anomaly'])

# Train Isolation Forest
contamination_rate = y_train.mean()  # Set contamination rate based on the proportion of anomalies in the training data
iso_forest = IsolationForest(contamination=contamination_rate, random_state=42)
iso_forest.fit(X_train)

# Predict on the test set
test_data = pd.DataFrame({'actual_anomaly': y_test})
test_data['scores'] = iso_forest.decision_function(X_test)
test_data['predicted_label'] = iso_forest.predict(X_test)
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



print(df)
# Visualize the anomalies detected by the model
plt.figure(figsize=(14, 8))
normal_data = df[~df.index.isin(test_data[test_data['predicted_label'] == 1].index)]
detected_anomalies = df[df.index.isin(test_data[test_data['predicted_label'] == 1].index)]
plt.scatter(normal_data['datetime'], [1] * len(normal_data), color='blue', label='Normal Data')
plt.scatter(detected_anomalies['datetime'], [1] * len(detected_anomalies), color='red', label='Detected Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection on Test Data Using Isolation Forest')
plt.legend()
plt.grid(True)
plt.show()

# Visualize the actual anomalies
plt.figure(figsize=(14, 8))
plt.scatter(df['datetime'], df['actual_anomaly'], color='green', marker='x', label='Actual Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Actual Anomaly')
plt.title('Actual Anomalies in the Data')
plt.legend()
plt.grid(True)
plt.show()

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

plt.figure(figsize=(14, 8))
plt.plot(df_test['datetime'], df_test['predicted_label'], color='red', label='Predicted Anomalies')
plt.plot(df_test['datetime'], df_test['actual_anomaly'], color='blue', label='Actual Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Anomaly')
plt.title('Time Series of Actual vs Predicted Anomalies')
plt.legend()
plt.show()

# Time series visualization highlighting anomalies
plt.figure(figsize=(14, 8))
plt.scatter(df_test['datetime'], df_test['predicted_label'], color='red', label='Predicted Anomalies')
plt.scatter(df_test['datetime'], df_test['actual_anomaly'], color='blue', label='Actual Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Anomaly')
plt.title('Time Series of Actual vs Predicted Anomalies')
plt.legend()
plt.show()

#df.to_csv('Log_Iso.csv', index=False)

'''
# Convert 'datetime' column to datetime
df['datetime'] = pd.to_datetime(df['datetime'])

# Set 'datetime' as the index
df.set_index('datetime', inplace=True)

# Label actual anomalies
df['actual_anomaly'] = df['message'].apply(lambda x: '[memory_anomalies]' in x)

# Example of creating a feature from service
df['service'] = df['service'].astype('category').cat.codes

# Vectorize log messages using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)  # Limit the number of features
log_message_tfidf = vectorizer.fit_transform(df['message'])

# Apply Truncated SVD to reduce dimensionality
svd = TruncatedSVD(n_components=100)  # Reduce to 100 components
log_message_reduced = svd.fit_transform(log_message_tfidf)

# Convert to DataFrame
log_message_df = pd.DataFrame(log_message_reduced, index=df.index)

# Combine with original DataFrame
df = pd.concat([df, log_message_df], axis=1)

# Drop the original message column
df.drop(columns=['message', 'Unnamed: 0'], inplace=True)

# Convert column names to strings to avoid mixed types issue
df.columns = df.columns.astype(str)
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(df.drop(columns=['actual_anomaly']),
                                                    df['actual_anomaly'],
                                                    test_size=0.2,
                                                    random_state=42)

# Initialize and fit the Isolation Forest model
isolation_forest = IsolationForest(contamination=0.01, random_state=42)
isolation_forest.fit(X_train)

# Identify predicted anomalies
train_predictions = isolation_forest.predict(X_train)
test_predictions = isolation_forest.predict(X_test)

# Compare predicted anomalies with actual anomalies
print("Training Set Performance:")
print(confusion_matrix(y_train, train_predictions))
print(classification_report(y_train, train_predictions))

print("\nTesting Set Performance:")
print(confusion_matrix(y_test, test_predictions))
print(classification_report(y_test, test_predictions))

# Plot anomalies over time for testing set
plt.figure(figsize=(10, 6))
test_anomaly_scores = isolation_forest.decision_function(X_test)
plt.plot(X_test.index, test_anomaly_scores, label='Anomaly Score')
plt.scatter(X_test.index[test_predictions == -1], test_anomaly_scores[test_predictions == -1], color='red', label='Predicted Anomalies')
plt.legend()
plt.show()

+++++++++++++++

# Initialize and fit the Isolation Forest model
isolation_forest = IsolationForest(contamination=0.01, random_state=42)
df['anomaly_score'] = isolation_forest.fit_predict(df.drop(columns=['actual_anomaly']))

# Identify predicted anomalies
df['predicted_anomaly'] = df['anomaly_score'] == -1

# Compare predicted anomalies with actual anomalies
print(confusion_matrix(df['actual_anomaly'], df['predicted_anomaly']))
print(classification_report(df['actual_anomaly'], df['predicted_anomaly']))

# Display the rows identified as anomalies
anomalies = df[df['predicted_anomaly']]
print(anomalies)

# Plot anomalies over time
plt.figure(figsize=(10, 6))
plt.plot(df.index, df['anomaly_score'], label='Anomaly Score')
plt.scatter(anomalies.index, anomalies['anomaly_score'], color='red', label='Predicted Anomalies')
plt.legend()
plt.show()

# Fill NaN values in the 'message' column with an empty string
df['message'] = df['message'].fillna('')

# Convert 'datetime' column to datetime
df['datetime'] = pd.to_datetime(df['datetime'])

# Set 'datetime' as the index
df.set_index('datetime', inplace=True)

# Example of creating a feature from service
df['service'] = df['service'].astype('category').cat.codes

# Vectorize log messages using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)  # Limit the number of features
log_message_tfidf = vectorizer.fit_transform(df['message'])

# Apply Truncated SVD to reduce dimensionality
svd = TruncatedSVD(n_components=100)  # Reduce to 100 components
log_message_reduced = svd.fit_transform(log_message_tfidf)

# Convert to DataFrame
log_message_df = pd.DataFrame(log_message_reduced, index=df.index)

# Combine with original DataFrame
df = pd.concat([df, log_message_df], axis=1)
# Drop the original message column
df.drop(columns=['message', 'Unnamed: 0'], inplace=True)

df.columns = df.columns.astype(str)

# Select features for anomaly detection
#features = df.columns.tolist()

# Initialize and fit the Isolation Forest model
isolation_forest = IsolationForest(contamination=0.07)
df['anomaly_score'] = isolation_forest.fit_predict(df)

# Identify anomalies
df['anomaly'] = df['anomaly_score'] == -1

# Display the rows identified as anomalies
anomalies = df[df['anomaly']]
print(anomalies)

# Plot anomalies over time
plt.figure(figsize=(10, 6))
plt.plot(df.index, df['anomaly_score'], label='Anomaly Score')
plt.scatter(anomalies.index, anomalies['anomaly_score'], color='red', label='Anomalies')
plt.legend()
plt.show()
'''
