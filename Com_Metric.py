import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from keras.layers import Input, Dense
from keras.models import Model
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from keras.models import Sequential
from keras.layers import Dense
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix,classification_report
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Load the labeled dataset for training the autoencoder
labeled_data = pd.read_csv('D:\\MSc.IT_Part_2\\MSc_Project\\AD_DevOps\\ADDO\\metric_detection_all.csv')
labeled_data['timestamp'] = pd.to_datetime(labeled_data['timestamp'], unit='ms')
labeled_data = labeled_data.sort_values(by='timestamp', ascending=True)
print(labeled_data)

plt.figure(figsize=(10, 6))
sns.scatterplot(x='timestamp', y='value', data=labeled_data)
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Timestamp vs. Value')
plt.show()

"""
plt.figure(figsize=(10, 6))
sns.lineplot(x='timestamp', y='value', data=labeled_data)
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Timestamp vs. Value')
plt.show()
"""
# Separate normal and anomalous data for training
normal_data = labeled_data[labeled_data['label'] == 0]
print(normal_data)
anomalous_data = labeled_data[labeled_data['label'] == 1]
print(anomalous_data)

timestamp_min = labeled_data['timestamp'].min()
timestamp_max = labeled_data['timestamp'].max()
print(timestamp_max)
print(timestamp_min)

value_min = labeled_data['value'].min()
value_max = labeled_data['value'].max()
print(value_max,value_min)

anomalous_data_min = anomalous_data['value'].min()
anomalous_data_max = anomalous_data['value'].max()
print(anomalous_data_max)
print(anomalous_data_min)

normal_data_min = normal_data['value'].min()
normal_data_max = normal_data['value'].max()
print(normal_data_max)
print(normal_data_min)


# Plot normal data
plt.figure(figsize=(10, 6))
plt.scatter(normal_data['timestamp'], normal_data['value'], color='blue', label='Normal Data')
plt.xlabel('timestamp')
plt.ylabel('value')
plt.title('Normal Data')
plt.legend()
plt.show()

# Plot anomalous data
plt.figure(figsize=(10, 6))
plt.scatter(anomalous_data['timestamp'], anomalous_data['value'], color='red', label='Anomalous Data')
plt.xlabel('timestamp')
plt.ylabel('value')
plt.title('Anomalous Data')
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))
plt.scatter(normal_data['timestamp'], normal_data['value'], color='blue', label='Normal Data')
plt.scatter(anomalous_data['timestamp'], anomalous_data['value'], color='red', label='Anomalous Data')
plt.xlabel('timestamp')
plt.ylabel('value')
plt.title('Normal Data')
plt.legend()
plt.show()

'''
# Create a scatter plot using Seaborn
plt.figure(figsize=(10, 6))
sns.lineplot(x='timestamp', y='value', data=labeled_data, hue='label', palette=['blue', 'red'])
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Timestamp vs. Value')
plt.legend(title='Label', loc='upper right')
plt.show()
'''

def autoencoder_anomaly_detection(data):

    data['timestamp'] = (data['timestamp'] - pd.Timestamp("1970-01-01")) // pd.Timedelta('1s')
    # Separate features (timestamp and value) from labels
    X = data[['timestamp', 'value']]
    y = data['label']

    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Shape of X_train:", X_train.shape)
    print("Data type of X_train:", X_train.dtypes)
    print("Number of NaN values in X_train:", X_train.isnull().sum())

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Define autoencoder model
    model = Sequential([
        Dense(16, activation='relu', input_shape=(2,)),
        Dense(8, activation='relu'),
        Dense(16, activation='relu'),
        Dense(2, activation=None)
    ])

    model.compile(optimizer='adam', loss='mse')

    # Train autoencoder
    model.fit(X_train_scaled, X_train_scaled, epochs=5, batch_size=32, validation_split=0.2)

    # Predict reconstruction errors
    reconstructions = model.predict(X_test_scaled)
    reconstruction_errors = np.mean(np.square(X_test_scaled - reconstructions), axis=1)
    print("reconstruction_errors:",reconstruction_errors)

    # Define anomaly threshold (e.g., using mean + 3 * standard deviation)
    threshold = np.mean(reconstruction_errors) + 3 * np.std(reconstruction_errors)
    print("threshold:",threshold)


    # Detect anomalies
    anomalies = X_test[reconstruction_errors > threshold]

    test_indices = X_test.index.values
    anomaly_indices_in_test_set = anomalies.index.intersection(X_test.index)
    reconstruction_errors_for_anomalies = reconstruction_errors[X_test.index.get_indexer(anomaly_indices_in_test_set)]

     # Convert anomaly indices to binary labels
    y_pred = np.zeros(len(y_test))
    anomaly_indices_in_test_set_clipped = anomaly_indices_in_test_set[anomaly_indices_in_test_set < len(y_pred)]
    y_pred[anomaly_indices_in_test_set_clipped] = 1

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Calculate precision
    precision = precision_score(y_test, y_pred, zero_division=1)

    # Calculate recall
    recall = recall_score(y_test, y_pred)

    # Calculate confusion matrix
    conf_matrix = confusion_matrix(y_test, y_pred)

    class_report = classification_report(y_test, y_pred)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("Confusion Matrix:")
    print(conf_matrix)
    print("\nClassification Report:")
    print(class_report)
    return anomalies, reconstruction_errors, anomaly_indices_in_test_set,test_indices,reconstruction_errors_for_anomalies

# Example usage
anomalies, reconstruction_errors, anomaly_indices_in_test_set,test_indices,reconstruction_errors_for_anomalies = autoencoder_anomaly_detection(normal_data)
print(anomalies)

# Filter reconstruction errors for anomalies detected in the test set


# Plot predicted anomalies along with reconstruction errors
plt.figure(figsize=(10, 6))
plt.scatter(test_indices, reconstruction_errors, color='blue', label='Reconstruction Error')
plt.scatter(anomaly_indices_in_test_set, reconstruction_errors_for_anomalies, color='red', label='Predicted Anomaly')
plt.xlabel('Index')
plt.ylabel('Reconstruction Error')
plt.title('Predicted Anomalies')
plt.legend()
plt.show()

'''
# Convert test set timestamps to datetime format
test_timestamps = sorted_data.loc[test_indices, 'timestamp']

# Plot predicted anomalies along with reconstruction errors
plt.figure(figsize=(10, 6))
plt.plot(test_timestamps, reconstruction_errors, color='blue', label='Reconstruction Error')
plt.scatter(anomalies['timestamp'], reconstruction_errors_for_anomalies, color='red', label='Predicted Anomaly')
plt.xlabel('Timestamp')
plt.ylabel('Reconstruction Error')
plt.title('Predicted Anomalies')
plt.legend()
plt.show()

'''
'''
# Use only the 'value' column for training
train_data = normal_data['value'].values.reshape(-1, 1)

# Define the autoencoder architecture
input_data = Input(shape=(1,))
encoded = Dense(5, activation='relu')(input_data)
decoded = Dense(1, activation='sigmoid')(encoded)

# Create the autoencoder model
autoencoder = Model(input_data, decoded)

# Compile the model
autoencoder.compile(optimizer='adam', loss='mse')

# Train the autoencoder
autoencoder.fit(train_data, train_data, epochs=5, batch_size=32, shuffle=True)

# Calculate the reconstruction error for normal data
reconstructed_normal_data = autoencoder.predict(train_data)
mse_normal = np.mean(np.square(train_data - reconstructed_normal_data))

# Set a threshold for anomaly detection (e.g., 2 times the mean MSE of normal data)
threshold = 2 * mse_normal

# Load the new dataset for anomaly detection
#new_data = pd.read_csv('/changepoint_data_0_from2019-01-01to2019-01-31_7848.csv')

# Use only the 'value' column of the new dataset
#test_data = new_data['value'].values.reshape(-1, 1)

# Use the autoencoder to reconstruct the new dataset
#reconstructed_data = autoencoder.predict(test_data)

# Calculate the reconstruction error for the new dataset
#mse_new = np.mean(np.square(test_data - reconstructed_data), axis=1)

# Identify anomalies based on the threshold
#anomalies_indices = np.where(mse_new > threshold)[0]

# Plot the new dataset with anomalies highlighted
plt.figure(figsize=(10, 6))
plt.plot(new_data['timestamp'], new_data['value'], color='blue', label='Normal Data')
plt.scatter(new_data.iloc[anomalies_indices]['timestamp'], new_data.iloc[anomalies_indices]['value'], color='red', label='Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection Using Autoencoder')
plt.legend()
plt.grid(True)
plt.show()

# Print indices of anomalies
print("Indices of anomalies:", anomalies_indices)

print(anomalous_data)
anomalies_indices = np.argwhere(mse_normal > threshold).flatten()
print(anomalies_indices)
# Plot the new dataset with anomalies highlighted
plt.figure(figsize=(10, 6))
plt.plot(labeled_data['timestamp'], labeled_data['value'], color='blue', label='Normal Data')
plt.scatter(labeled_data.iloc[anomalies_indices]['timestamp'], labeled_data.iloc[anomalies_indices]['value'], color='red', label='Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection Using Autoencoder')
plt.legend()
plt.grid(True)
plt.show()

print(anomalous_data)
anomalies_indices = labeled_data['label'] == 1
print("ind:",anomalies_indices)
# Plot the new dataset with anomalies highlighted
plt.figure(figsize=(10, 6))
plt.plot(labeled_data['timestamp'], labeled_data['value'], color='blue', label='Normal Data')
plt.scatter(labeled_data[anomalies_indices]['timestamp'], labeled_data[anomalies_indices]['value'], color='red', label='Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection Using Autoencoder')
plt.legend()
plt.grid(True)
plt.show()
'''