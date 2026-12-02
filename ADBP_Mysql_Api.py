import requests
import pandas as pd
import pymysql

# Function to fetch data from GitHub
def fetch_data_from_github(url,header):
    response = requests.get(url,headers=header)
    response.raise_for_status()  # Check that the request was successful
    return pd.read_csv(url)

# Function to get existing records from MySQL
def get_existing_records(cursor, table_name, unique_column):
    query = f"SELECT {unique_column} FROM {table_name}"
    cursor.execute(query)
    return {row[0] for row in cursor.fetchall()}

# Function to insert new records into MySQL
def insert_new_records(cursor, connection, table_name, data):
    insert_query = f"INSERT INTO {table_name} (id, date, code_rows_commits, builds_failed, tests_failed, deliveries_failed, cc_issues, gh_issues, anomaly) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)"
    cursor.executemany(insert_query, data)
    connection.commit()

# Fetch data from GitHub
url = 'https://raw.githubusercontent.com/SahilDhawde/ADIDO_Data/main/ADBP_Data/dataset.csv?token=GHSAT0AAAAAACSNJ7IL6VAMEA5R3D4L53XSZTJK6MA'

#response = requests.get(url, headers=headers)  # Replace with your GitHub URL
data = fetch_data_from_github(url,headers)

# MySQL connection details
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'adbp',
    'port': 333
}

# Connect to the database
connection = pymysql.connect(**db_config)
cursor = connection.cursor()

# Table and unique column details
table_name = 'adbp_dataset'
unique_column = 'id'  # Change this to your unique column

# Get existing records
existing_records = get_existing_records(cursor, table_name, unique_column)

# Filter new records
new_data = data[~data[unique_column].isin(existing_records)]

# Convert DataFrame to list of tuples
new_data_tuples = list(new_data.itertuples(index=False, name=None))

# Insert new records
if new_data_tuples:
    insert_new_records(cursor, connection, table_name, new_data_tuples)

# Close the connection
cursor.close()
connection.close()

print("New data uploaded successfully")

# Print the first few rows of the new data (for verification)
print(new_data.head())


import pymysql
import numpy as np
import schedule
import time
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

# MySQL connection details
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'adbp',
    'port': 333
}

def adbp_process():
    # Establish a database connection
    connection = pymysql.connect(**db_config)

    # Fetch the data from the MySQL table
    query = "SELECT * FROM adbp_dataset"
    df = pd.read_sql(query, connection)

    # Close the connection
    connection.close()

    print(df)

    # Separate features and the actual anomaly column
    X = df[['code_rows_commits', 'builds_failed', 'tests_failed', 'deliveries_failed', 'cc_issues', 'gh_issues']]
    y_true = df['anomaly'].values  # Actual anomalies

    # Train LOF model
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

adbp_process()
#schedule.every().day.at("03:00").do(adbp_process)

# Keep the script running
#while True:
#    schedule.run_pending()
#   time.sleep(1)

