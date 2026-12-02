import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
from keras.layers import Input, Dense, Dropout
from keras.models import Model
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Load the data
df = pd.read_csv('D:\\MSc.IT_Part_2\\MSc_Project\\AD_DevOps\\ADDO\\ADDO_PY\\log_all.csv')

# Fill NaN values in the 'message' column with an empty string
df['message'] = df['message'].fillna('')

# Add actual anomaly column
df['actual_anomaly'] = df['message'].apply(lambda x: '[memory_anomalies]' in x)

# Convert datetime column to datetime type
df['datetime'] = pd.to_datetime(df['datetime'])

# Encode categorical variables
df = pd.get_dummies(df, columns=['service'])

# Normalize numerical variables
scaler = StandardScaler()
# Extracting timestamp as numeric values for normalization
df['timestamp'] = df['datetime'].astype(np.int64) / 10**9  # Convert to seconds
df[['timestamp']] = scaler.fit_transform(df[['timestamp']])

# Drop the original datetime column
df = df.drop(['datetime'], axis=1)

# Train-test split
X_train, X_test, df_train, df_test = train_test_split(df.drop(['message', 'actual_anomaly'], axis=1), df, test_size=0.5, random_state=42)

# Define the autoencoder model
input_dim = X_train.shape[1]
encoding_dim = 14  # Number of neurons in the bottleneck layer

input_layer = Input(shape=(input_dim,))
encoder = Dense(encoding_dim, activation="relu")(input_layer)
encoder = Dense(int(encoding_dim / 2), activation="relu")(encoder)
encoder = Dense(int(encoding_dim / 4), activation="relu")(encoder)
decoder = Dense(int(encoding_dim / 2), activation='relu')(encoder)
decoder = Dense(encoding_dim, activation='relu')(decoder)
decoder = Dense(input_dim, activation='sigmoid')(decoder)

autoencoder = Model(inputs=input_layer, outputs=decoder)

# Compile the model
autoencoder.compile(optimizer='adam', loss='mean_squared_error')

# Train the autoencoder
autoencoder.fit(X_train, X_train, epochs=50, batch_size=32, shuffle=True, validation_data=(X_test, X_test))

# Use the trained autoencoder to reconstruct the test data
reconstructed_data = autoencoder.predict(X_test)

# Calculate reconstruction errors
reconstruction_errors = np.mean(np.power(X_test - reconstructed_data, 2), axis=1)

reconstruction_errors_reshaped = reconstruction_errors.reshape(-1, 1)

# Determine the contamination rate (percentage of anomalies in the training data)
contamination_rate = df['actual_anomaly'].mean()

# Train Isolation Forest on the reconstruction errors
isolation_forest = IsolationForest(contamination=contamination_rate, random_state=42)
isolation_forest.fit(reconstruction_errors.reshape(-1, 1))

# Predict anomalies using Isolation Forest
predicted_anomalies = isolation_forest.predict(reconstruction_errors.reshape(-1, 1))
predicted_anomalies = np.where(predicted_anomalies == -1, 1, 0)

# Add predicted anomalies to the test dataframe
df_test['predicted_anomaly'] = predicted_anomalies

# Evaluate the model
y_true = df_test['actual_anomaly']
y_pred = df_test['predicted_anomaly']
print("Test Data Metrics:")
print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred, zero_division=1))
print("Recall:", recall_score(y_true, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
print("\nClassification Report:")
print(classification_report(y_true, y_pred, zero_division=1))
