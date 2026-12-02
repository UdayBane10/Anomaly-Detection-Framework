import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
from keras.layers import Input, Dense, Dropout
from keras.models import Model
from sklearn.impute import SimpleImputer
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



vectorizer = TfidfVectorizer(max_features=5000)  # Adjust max_features based on your dataset size
tfidf_matrix = vectorizer.fit_transform(df['message'])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(tfidf_matrix, df['actual_anomaly'], test_size=0.5, random_state=42, stratify=df['actual_anomaly'])

# Train Isolation Forest
contamination_rate = 0.02  # Set contamination rate based on the proportion of anomalies in the training data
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

df_test = df.iloc[test_data.index].copy()
df_test['predicted_label'] = test_data['predicted_label'].values
df_test['actual_anomaly'] = test_data['actual_anomaly'].values


print(df_test)
#test_data.to_csv('Log_auto.csv', index=False)
df_test.to_csv('Log_auto.csv', index=False)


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


# Train-test split
X_Train, X_Test, df_train, df_test = train_test_split(df.drop(['message', 'actual_anomaly'], axis=1), df, test_size=0.5, random_state=42)

# Define the autoencoder model
input_dim = X_train.shape[1]
encoding_dim = 14  # Number of neurons in the bottleneck layer

input_layer = Input(shape=(input_dim,))
encoder = Dense(encoding_dim, activation="relu")(input_layer)
encoder = Dense(int(encoding_dim / 2), activation="relu")(encoder)
encoder = Dense(int(encoding_dim / 2), activation="relu")(encoder)
encoder = Dense(int(encoding_dim / 2), activation="relu")(encoder)
encoder = Dense(int(encoding_dim / 4), activation="relu")(encoder)
decoder = Dense(int(encoding_dim / 2), activation='relu')(encoder)
decoder = Dense(encoding_dim, activation='relu')(decoder)
decoder = Dense(input_dim, activation='sigmoid')(decoder)

autoencoder = Model(inputs=input_layer, outputs=decoder)

# Compile the model
autoencoder.compile(optimizer='adam', loss='mean_squared_error')

# Train the autoencoder
#autoencoder.fit(X_train, X_train, epochs=5, batch_size=32, shuffle=True, validation_data=(X_test, X_test))

# Use the trained autoencoder to reconstruct the test data
#reconstructed_data = autoencoder.predict(X_test)

# Calculate reconstruction errors
#reconstruction_errors = np.mean(np.power(X_test - reconstructed_data, 2), axis=1)



# Visualize anomalies on the time series
plt.figure(figsize=(14, 8))
plt.scatter(df_test['datetime'], df_test['predicted_label'], color='blue', label='Normal Data')
detected_anomalies = df_test[df_test['predicted_label'] == 1]
plt.scatter(detected_anomalies['datetime'], detected_anomalies['predicted_label'], color='red', label='Detected Anomalies')
actual_anomalies = df_test[df_test['actual_anomaly'] == True]
plt.scatter(actual_anomalies['datetime'], actual_anomalies['actual_anomaly'], color='green', marker='x', label='Actual Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Anomaly')
plt.title('Anomaly Detection on Test Data Using Autoencoder and Isolation Forest')
plt.legend()
plt.grid(True)
plt.show()
