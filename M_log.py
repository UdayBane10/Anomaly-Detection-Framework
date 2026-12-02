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
from keras.layers import Input, Dense, Dropout
from keras.callbacks import EarlyStopping
import os
import re
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

'''
data = pd.read_csv('D:\MSc.IT_Part_2\MSc_Project\AD_DevOps\ADDO\ADDO_PY\log_all.csv')
# Sample data
data = """datetime,service,message,Unnamed: 0
2021-07-01,dbservice1,"2021-07-01 11:54:27,616 | WARNING | 0.0.0.4 | 172.17.0.3 | dbservice1 | [memory_anomalies] trigger a high memory program, start at 2021-07-01 11:44:26.882752 and lasts 600 seconds and use 1g memory",
2021-07-01,dbservice1,"2021-07-01 12:25:08,804 | WARNING | 0.0.0.4 | 172.17.0.3 | dbservice1 | [normal memory freed label] lasts ten minutes",
2021-07-01,dbservice1,"2021-07-01 22:33:05,033 | WARNING | 0.0.0.4 | 172.17.0.3 | dbservice1 | [memory_anomalies] trigger a high memory program, start at 2021-07-01 22:23:04.230332 and lasts 600 seconds and use 1g memory",
2021-07-01,dbservice2,"2021-07-01 12:54:56,480 | WARNING | 0.0.0.2 | 172.17.0.2 | dbservice2 | [memory_anomalies] trigger a high memory program, start at 2021-07-01 12:44:55.798971 and lasts 600 seconds and use 1g memory",
2021-07-01,dbservice2,"2021-07-01 15:10:23,517 | WARNING | 0.0.0.2 | 172.17.0.2 | dbservice2 | [memory_anomalies] trigger a high memory program, start at 2021-07-01 15:00:22.680775 and lasts 600 seconds and use 1g memory",
2021-07-01,webservice2,"2021-07-01 11:16:52,953 | WARNING | 0.0.0.3 | 172.17.0.4 | webservice2 | [memory_anomalies] trigger a high memory program, start at 2021-07-01 11:06:52.249428 and lasts 600 seconds and use 1g memory",
"""
'''
# Load the data into a DataFrame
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

# Prepare data for training autoencoder
X_train = df[['datetime']]
X_train['anomaly'] = df['message'].apply(lambda x: 1 if '[memory_anomalies]' in x else 0)

# Convert datetime to numerical representation
#X_train['datetime'] = pd.to_datetime(X_train['datetime']).astype(int)

# Define autoencoder model
input_dim = X_train.shape[1]
encoding_dim = 1

input_layer = tf.keras.layers.Input(shape=(input_dim,))
encoder_layer = tf.keras.layers.Dense(encoding_dim, activation='relu')(input_layer)
decoder_layer = tf.keras.layers.Dense(input_dim, activation='sigmoid')(encoder_layer)

autoencoder = tf.keras.models.Model(input_layer, decoder_layer)
autoencoder.compile(optimizer='adam', loss='mean_squared_error')

# Train the autoencoder
autoencoder.fit(X_train, X_train, epochs=100, batch_size=32, shuffle=True, validation_split=0.2)

# Use the trained autoencoder to reconstruct data
reconstructed_data = autoencoder.predict(X_train)
mse = np.mean(np.power(X_train - reconstructed_data, 2), axis=1)

# Visualize reconstruction error
plt.hist(mse, bins=50)
plt.xlabel("Reconstruction Error")
plt.ylabel("Frequency")
plt.title("Histogram of Reconstruction Error")
plt.show()

# Identify anomalies
threshold = np.max(mse)
anomalies = df[mse > threshold]

print("Detected Anomalies:")
print(anomalies)