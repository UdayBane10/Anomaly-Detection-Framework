
from influxdb import InfluxDBClient
import pandas as pd

# Connect to InfluxDB
client = InfluxDBClient(host='localhost', port=8086, username='Sahil Dhawde', password='Sahild333$', database='try')
print(client)

# Read CSV file into DataFrame
csv_file = 'D:\MSc.IT_Part_2\MSc_Project\Datasets\ADAS_Data\metric\mobservice1_0.0.0.1_docker_cpu_core_5_ticks_2021-07-01_2021-07-15.csv'
df = pd.read_csv(csv_file)

print(df.shape)

df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ns')
print(df['timestamp'])


# Convert DataFrame to InfluxDB JSON format
json_body = []
for index, row in df.iterrows():
    data_point = {
        "measurement":  csv_file.split('.')[0],  # Name of the measurement
        #"tags": {"tag1": "value1", "tag2": "value2"},  # Tags if any
        "time": row['timestamp'].isoformat(),  # Timestamp column
        "fields": {
            "value": row['value'],  # Field 1
              # Field 2
            # Add more fields as needed
        }
    }
    json_body.append(data_point)
    print(data_point)

# Write data to InfluxDB
client.write_points(json_body)
print("data load sucessfully...")


