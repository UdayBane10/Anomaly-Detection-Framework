import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
import pymysql
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

#df=pd.read_csv('D:\MSc.IT_Part_2\MSc_Project\AD_DevOps\ADDO\ADDO_PY\dataset.csv')
 
#print(df)

db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'adbp',
    'port': 333
}
connection = pymysql.connect(**db_config)

# Fetch the data from the MySQL table
query = "SELECT * FROM adbp_dataset"
df = pd.read_sql(query, connection)

# Close the connection
connection.close()

print(df)

X =df[['code_rows_commits', 'builds_failed', 'tests_failed', 'deliveries_failed', 'cc_issues', 'gh_issues']]
y_true = df['anomaly'].values  # Actual anomalies

# Train 
n_neighbors = 20
lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=0.15)
y_pred = lof.fit_predict(X)

# Convert LOF output to binary labels (1 for anomaly, 0 for normal)
y_pred = np.where(y_pred == -1, 1, 0)

# Add predictions to the DataFrame
df['predicted_anomaly'] = y_pred

print("Test Data Metrics:")
print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))

# Compare predictions with actual anomalies
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

print(df)

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
sns.scatterplot(x=df.index, y='code_rows_commits', hue='anomaly', data=df, palette={0: 'blue', 1: 'red'}, legend='full')
plt.title('Actual Anomalies')
plt.xlabel('Index')
plt.ylabel('Code Rows Commits')
for i in range(len(df)):
    plt.text(i, df['code_rows_commits'][i], str(i), horizontalalignment='right', size='medium', color='black', weight='semibold')

plt.subplot(1, 2, 2)
sns.scatterplot(x=df.index, y='code_rows_commits', hue='predicted_anomaly', data=df, palette={0: 'blue', 1: 'red'}, legend='full')
plt.title('Predicted Anomalies')
plt.xlabel('Index')
plt.ylabel('Code Rows Commits')
for i in range(len(df)):
    plt.text(i, df['code_rows_commits'][i], str(i), horizontalalignment='right', size='medium', color='black', weight='semibold')
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
sns.scatterplot(x='code_rows_commits', y='tests_failed', hue='anomaly', data=df, palette={0: 'blue', 1: 'red'}, legend='full')
plt.title('Actual Anomalies')
plt.xlabel('code_rows_commits')
plt.ylabel('tests_failed')
for i in range(len(df)):
    plt.text(df['code_rows_commits'][i],df['tests_failed'][i], str(i), horizontalalignment='right', size='medium', color='black', weight='semibold')

plt.subplot(1, 2, 2)
sns.scatterplot(x='code_rows_commits', y='tests_failed', hue='predicted_anomaly', data=df, palette={0: 'blue', 1: 'red'}, legend='full')
plt.title('Predicted Anomalies')
plt.xlabel('code_rows_commits')
plt.ylabel('tests_failed')
for i in range(len(df)):
    plt.text(df['code_rows_commits'][i],df['tests_failed'][i], str(i), horizontalalignment='right', size='medium', color='black', weight='semibold')

plt.tight_layout()
plt.show()

print("+++++++++++Additional+++++++++++++++++++++")
svm = OneClassSVM(nu=0.16, kernel="rbf", gamma=0.005)
y_pred_svm = svm.fit_predict(X)

# Convert SVM output to binary labels (1 for anomaly, 0 for normal)
y_pred_svm = np.where(y_pred_svm == -1, 1, 0)

# Initialize and train the Isolation Forest model
iso_forest = IsolationForest(contamination=0.1, random_state=42)
y_pred_iso = iso_forest.fit_predict(X)

# Convert Isolation Forest output to binary labels (1 for anomaly, 0 for normal)
y_pred_iso = np.where(y_pred_iso == -1, 1, 0)

# Add predictions to the DataFrame
df['predicted_anomaly_svm'] = y_pred_svm
df['predicted_anomaly_iso'] = y_pred_iso

print("Test Data Metrics:")
print("Accuracy:", accuracy_score(y_true, y_pred_svm))
print("Precision:", precision_score(y_true, y_pred_svm))
print("Recall:", recall_score(y_true, y_pred_svm))


# Compare predictions with actual anomalies for SVM
print("Confusion Matrix for SVM:")
print(confusion_matrix(y_true, y_pred_svm))

print("\nClassification Report for SVM:")
print(classification_report(y_true, y_pred_svm))

print("Test Data Metrics:")
print("Accuracy:", accuracy_score(y_true, y_pred_iso))
print("Precision:", precision_score(y_true, y_pred_iso))
print("Recall:", recall_score(y_true, y_pred_iso))

# Compare predictions with actual anomalies for Isolation Forest
print("Confusion Matrix for Isolation Forest:")
print(confusion_matrix(y_true, y_pred_iso))

print("\nClassification Report for Isolation Forest:")
print(classification_report(y_true, y_pred_iso))

# Print the DataFrame with actual and predicted anomalies
print(df)

# Visualization
plt.figure(figsize=(18, 6))

# Actual Anomalies
plt.subplot(1, 3, 1)
sns.scatterplot(x=df.index, y='code_rows_commits', hue='anomaly', data=df, palette={0: 'blue', 1: 'red'}, legend='full')
plt.title('Actual Anomalies')
plt.xlabel('Index')
plt.ylabel('Code Rows Commits')
for i in range(len(df)):
    plt.text(i, df['code_rows_commits'][i], str(i), horizontalalignment='right', size='medium', color='black', weight='semibold')

# SVM Predicted Anomalies
plt.subplot(1, 3, 2)
sns.scatterplot(x=df.index, y='code_rows_commits', hue='predicted_anomaly_svm', data=df, palette={0: 'blue', 1: 'red'}, legend='full')
plt.title('SVM Predicted Anomalies')
plt.xlabel('Index')
plt.ylabel('Code Rows Commits')
for i in range(len(df)):
    plt.text(i, df['code_rows_commits'][i], str(i), horizontalalignment='right', size='medium', color='black', weight='semibold')

# Isolation Forest Predicted Anomalies
plt.subplot(1, 3, 3)
sns.scatterplot(x=df.index, y='code_rows_commits', hue='predicted_anomaly_iso', data=df, palette={0: 'blue', 1: 'red'}, legend='full')
plt.title('Isolation Forest Predicted Anomalies')
plt.xlabel('Index')
plt.ylabel('Code Rows Commits')
for i in range(len(df)):
    plt.text(i, df['code_rows_commits'][i], str(i), horizontalalignment='right', size='medium', color='black', weight='semibold')

plt.tight_layout()
plt.show()


# Save to CSV
#df.to_csv('ADBP_datasets_main.csv', index=False)

# Print the DataFrame with actual and predicted anomalies
print(df)
