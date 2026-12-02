import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import tensorflow as tf
from keras.models import Model
from keras.models import Sequential
from sklearn.ensemble import IsolationForest
from keras.layers import Input, Dense, Dropout, BatchNormalization
from keras.callbacks import EarlyStopping
from imblearn.over_sampling import SMOTE
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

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
train_data, test_data = train_test_split(labeled_data, test_size=0.4, random_state=42, stratify=labeled_data['label'])

# Standardize the data
scaler = StandardScaler()
train_data['scaled_value'] = scaler.fit_transform(train_data[['value']])
test_data['scaled_value'] = scaler.transform(test_data[['value']])

X_train = train_data[['scaled_value']]
y_train = train_data['label']

# Apply SMOTE to balance the dataset
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Prepare data for training Autoencoder (only use normal data)
normal_train_data = train_data[train_data['label'] == 0]['scaled_value'].values.reshape(-1, 1)

# Build the Autoencoder model
input_dim = normal_train_data.shape[1]
encoding_dim = 14
input_layer = Input(shape=(input_dim,))
encoder = Dense(encoding_dim, activation="relu")(input_layer)
encoder = BatchNormalization()(encoder)
encoder = Dropout(0.3)(encoder)
encoder = Dense(7, activation="relu")(encoder)
encoder = BatchNormalization()(encoder)
encoder = Dropout(0.3)(encoder)
encoder = Dense(encoding_dim, activation="relu")(encoder)
decoder = Dense(input_dim, activation='linear')(encoder)
autoencoder = Model(inputs=input_layer, outputs=decoder)
'''
encoder=Sequential([
        Dense(16, activation='relu'),
        Dense(8, activation='relu'),
        Dense(4, activation='relu')])(input_shape=(2,))

decoder=Sequential([
        Dense(8, activation='relu'),
        Dense(16, activation='relu'),
        Dense(2, activation='sigmoid')])(encoder)

autoencoder=Model(inputs=input,outputs=decoder)
'''
autoencoder.compile(optimizer='adam', loss='mean_squared_error')

early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Train the Autoencoder
history=autoencoder.fit(normal_train_data, normal_train_data, 
                epochs=100, 
                batch_size=32, 
                shuffle=True, 
                validation_split=0.2,
                verbose=1,
                callbacks=[early_stopping])

# Predict on the test set
test_data_scaled = scaler.transform(test_data['value'].values.reshape(-1, 1))
reconstructions = autoencoder.predict(test_data_scaled)
mse = np.mean(np.power(test_data_scaled - reconstructions, 2), axis=1)
test_data['reconstruction_error'] = mse

# Define threshold for anomaly detection
threshold = np.percentile(test_data['reconstruction_error'], 95)  # Adjust this as needed
print(threshold)

# Predict anomalies
test_data['predicted_label'] = test_data['reconstruction_error'] > threshold
test_data['predicted_label'] = test_data['predicted_label'].astype(int)

iso_forest = IsolationForest(contamination=0.005, random_state=42)
iso_forest.fit(train_data[['scaled_value']])
test_data['isolation_forest_score'] = iso_forest.decision_function(test_data[['scaled_value']])
test_data['isolation_forest_predicted_label'] = iso_forest.predict(test_data[['scaled_value']])
test_data['isolation_forest_predicted_label'] = test_data['isolation_forest_predicted_label'].map({1: 0, -1: 1})

# === Combine Predictions ===
test_data['final_predicted_label'] = test_data.apply(
    lambda row: 1 if row['predicted_label'] == 1 or row['isolation_forest_predicted_label'] == 1 else 0, axis=1)

print(test_data)
test_data.to_csv('Metrics_Auto_7.csv', index=False)
true_labels_test = test_data['label'].values
predicted_labels_test = test_data['final_predicted_label'].values
# Calculate metrics on the test set
#true_labels_test = test_data['label'].values
#predicted_labels_test = test_data['predicted_label'].values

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


# Visualize the results
plt.figure(figsize=(14, 8))
plt.scatter(test_data['timestamp'], test_data['value'], color='blue', label='Normal Data')
detected_anomalies = test_data[test_data['predicted_label'] == 1]
plt.scatter(detected_anomalies['timestamp'], detected_anomalies['value'], color='red', label='Detected Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection on Test Data Using Autoencoder')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(14, 8))
plt.scatter(test_data['timestamp'], test_data['value'], color='blue', label='Normal Data')
actual_anomalies = test_data[test_data['label'] == 1]
plt.scatter(actual_anomalies['timestamp'], actual_anomalies['value'], color='green', marker='x', label='Actual Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection on Test Data Using Autoencoder')
plt.legend()
plt.grid(True)
plt.show()

# Visualize the anomalies using Seaborn
plt.figure(figsize=(10, 6))
sns.scatterplot(x='timestamp', y='value', data=test_data, color='blue', label='Normal Data')
sns.scatterplot(x=test_data[test_data['predicted_label'] == 1]['timestamp'], y=test_data[test_data['predicted_label'] == 1]['value'], color='red', label='Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Value')
plt.title('Anomaly Detection Using Autoencoder')
plt.legend()
plt.grid(True)
plt.show()
