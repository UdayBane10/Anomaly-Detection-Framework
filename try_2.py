
from influxdb_client import InfluxDBClient
from influxdb_client.client.write_api import SYNCHRONOUS
import pandas as pd
from influxdb_client import InfluxDBClient, Point, WritePrecision


# Replace with your actual credentials
bucket = "try"
token = "afF7MzByDhoOgVtE9oYl07eBWOB61ccRd7almO8wwsfBWd8U-NlqQvpIbMgbC1duLjSl3f3XmwkK8vxoYixdcg=="
org = "Prac"

# Create the InfluxDB client
client = InfluxDBClient(url="http://localhost:8086", token=token, org=org)

try:
    # Attempt to query some data
    query = 'from(bucket:"{}") |> range(start: -10m)'.format(bucket)
    tables = client.query_api().query(query)
    
    # If the query succeeds, print some information from the response
    for table in tables:
        print(table)
        for row in table.records:
            print(row.values)

    print("Connection to InfluxDB successful!")

except Exception as e:
    # If an error occurs, print the error message
    print("Connection to InfluxDB failed:", e)

# Read CSV file into DataFrame
csv_file = 'D:\MSc.IT_Part_2\MSc_Project\Datasets\Try_1.csv'
df = pd.read_csv(csv_file)

print(df.shape)

df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms').dt.strftime('%Y-%m-%d T%H:%M:%SZ')
print(df['timestamp'])

write_api = client.write_api(write_options=SYNCHRONOUS)

# Convert DataFrame to InfluxDB JSON format
#json_body = []
for index, row in df.iterrows():
    data_point = {
        "measurement": 'Data_try_3',  # Name of the measurement
        #"tags": {"tag1": "value1", "tag2": "value2"},  # Tags if any
        "time": row['timestamp'], #.isoformat(),  # Timestamp column
        "fields": {
            "value": row['value'],  # Field 1
              # Field 2
            # Add more fields as needed
        }
    }
    #json_body.append(data_point)
    #print(data_point)

    # Write data to InfluxDB
    write_api.write(bucket=bucket, org=org, record=data_point)
    #client.write_points(json_body)

print("data load sucessfully...")



"""

import influxdb_client, os, time
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

token = "afF7MzByDhoOgVtE9oYl07eBWOB61ccRd7almO8wwsfBWd8U-NlqQvpIbMgbC1duLjSl3f3XmwkK8vxoYixdcg=="
org = "Prac"
url = "http://localhost:8086"

write_client = influxdb_client.InfluxDBClient(url=url, token=token, org=org)


bucket="try"

write_api = write_client.write_api(write_options=SYNCHRONOUS)
   
for value in range(5):
  point = (
    Point("measurement1")
    .tag("tagname1", "tagvalue1")
    .field("field1", value)
  )
  write_api.write(bucket=bucket, org="Prac", record=point)
  time.sleep(1) # separate points by 1 second

print("data load sucessfully...")

"""
