import requests
import csv
from influxdb import InfluxDBClient
from influxdb_client.client.write_api import SYNCHRONOUS
import pandas as pd
from influxdb_client import InfluxDBClient, Point, WritePrecision
from io import StringIO

# GitHub repository information
github_username = "SahilDhawde"

repository_name = "SahilDhawde/ADIDO_Data"
file_path = "ADAS_Data/MicroSS/run/"

#credentials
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

# Download CSV file from GitHub
response = requests.get(
    f"https://api.github.com/repos/SahilDhawde/ADIDO_Data/contents",
    auth=(github_username, github_token)
)
#print(response.content)


# GitHub repository URL
github_repo_url = 'https://api.github.com/repos/SahilDhawde/ADIDO_Data/contents/ADAS_Data/MicroSS/run/'
#https://github.com/SahilDhawde/ADIDO_Data/blob/main/ADAS_Data/MicroSS/run/run_table_2021-07.csv

# Function to fetch and print CSV files from GitHub repository directory
def print_csv_files_from_github(url):
    response = requests.get(url,auth=(github_username, github_token))
    #print(response.content)
    if response.status_code == 200:
        files = response.json()
        for file in files:
            if file['name'].endswith('.csv'):
                print(file['name'])
    else:
        print("Failed to fetch data from GitHub:", response.status_code)

# Print CSV files from GitHub repository directory
print_csv_files_from_github(github_repo_url)

def fetch_csv_files_from_github(url):
    response = requests.get(url,auth=(github_username, github_token))
    if response.status_code == 200:
        files = response.json()
        csv_files = [file['download_url'] for file in files if file['name'].endswith('.csv')]
        print(csv_files)
        return csv_files
        
    else:
        print("Failed to fetch data from GitHub:", response.status_code)
        return []
    
def concatenate_csv_files(csv_files):
    dfs = []
    for csv_file_url in csv_files:
        response = requests.get(csv_file_url)
        if response.status_code == 200:
            csv_data = response.text
            df = pd.read_csv(StringIO(csv_data))
            dfs.append(df)
        else:
            print("Failed to fetch CSV data from GitHub:", response.status_code)
    concatenated_df = pd.concat(dfs, ignore_index=True)
    return concatenated_df



# Function to upload CSV data to InfluxDB
def upload_csv_to_influxdb(csv_files):
    for csv_file_url in csv_files:
        response = requests.get(csv_file_url,auth=(github_username, github_token))
        if response.status_code == 200:
            csv_data = StringIO(response.text)
            reader = csv.reader(csv_data)
            headers = next(reader)  # Assuming first row contains headers

            write_api = client.write_api(write_options=SYNCHRONOUS)

            for row in reader:
                data_points = []
                # Assuming first column is timestamp
                timestamp = pd.to_datetime(row[0],errors='coerce')
                if pd.notnull(pd.to_datetime(row[0])):
                    timestamp = timestamp.strftime('%Y-%m-%dT%H:%M:%SZ')
                    data_point = {
                    "measurement": "Log_data",
                    "time": timestamp,
                    "fields": {}
                    }
                    for i in range(1, len(headers)):
                        data_point["fields"][headers[i]] = row[i]
                        data_points.append(data_point)
                    # Create JSON data point
                
            
                    # Write data points to InfluxDB
                    #client.write_points(data_points)
                    #write_api.write(bucket=bucket, org=org, record=data_points)
                    
                else:
                        print(f"Invalid timestamp format in row: {row}")
                #print(data_points)
        else:
            print("Failed to fetch CSV data from GitHub:", response.status_code)

csv_files = fetch_csv_files_from_github(github_repo_url)

#print(fetch_csv_files_from_github(github_repo_url))
upload_csv_to_influxdb(csv_files)

combined_df = concatenate_csv_files(csv_files)


# Display the concatenated DataFrame
print(combined_df)

#combined_df.to_csv('log_all.csv', index=False)

print("Combined DataFrame downloaded to combined_data.csv")




'''
if response.status_code == 200:
    print("Done")
    # Parse CSV data
    csv_data = response.text.splitlines()
    csv_reader = csv.DictReader(csv_data)
    #print("DAta",csv_data)
    #print("reader:",csv_reader)

    df = pd.DataFrame(csv_reader)
    print(df)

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
    print("Data uploaded to InfluxDB successfully.")

else:
    print("Failed to download CSV file from GitHub.")

'''

'''
if response.status_code == 200:
    # Parse the JSON response to get file paths and types
    files = response.json()
    #print(response.content)
    # Filter out CSV files
    csv_files = [file['path'] for file in files if file['type'] == 'file' and file['path'].endswith('.csv')]
    #print(csv_files)
    # Loop through each CSV file

    for csv_file in csv_files:
        # Download CSV file from GitHub
        response = requests.get(
            f"https://raw.githubusercontent.com/SahilDhawde/ADIDO_Data/{csv_file}",
            auth=(github_username, github_token)
        )
        

        if response.status_code == 200:
            # Parse CSV data
            csv_data = response.text.splitlines()
            csv_reader = csv.reader(csv_data)
            #
            # Create DataFrame from CSV data
            df = pd.DataFrame(csv_reader)

            # Convert timestamp to appropriate format
            if not df.empty and len(df.columns) > 0:
                df[0] = pd.to_datetime(df[0], unit='ms').dt.strftime('%Y-%m-%d T%H:%M:%SZ')

                # Write data to InfluxDB
                write_api = client.write_api(write_options=SYNCHRONOUS)

                for index, row in df.iterrows():
                    data_point = {
                        "measurement": f'Data_{csv_file.replace(".csv", "")}',  # Name of the measurement
                        "time": row[0], 
                        "fields": {
                            "value": row[1],  # Field 1
                            # Add more fields as needed
                        }
                    }
                    #write_api.write(bucket=bucket, org=org, record=data_point)
                    
                print(data_point)

                
                print(f"Data from '{csv_file}' uploaded to InfluxDB successfully.")
            else:
                print(f"CSV file '{csv_file}' is empty or has no data.")
        else:
            print(f"Failed to download CSV file '{csv_file}' from GitHub.")
else:
    print("Failed to retrieve repository contents from GitHub.")
'''
'''
# Function to fetch CSV data from GitHub and upload to InfluxDB
def upload_csv_from_github_to_influxdb(repo_url):
    response = requests.get(repo_url)
    if response.status_code == 200:
        zip_file = response.content
        with zip.ZipFile(StringIO.BytesIO(zip_file)) as z:
            for filename in z.namelist():
                if filename.endswith('.csv'):
                    csv_file = z.read(filename).decode('utf-8')
                    csv_data = StringIO(csv_file)
                    reader = csv.reader(csv_data)
                    headers = next(reader)  # Assuming first row contains headers
                    for row in reader:
                        data_points = []
                        # Assuming first column is timestamp
                        timestamp = row[0]
                        # Create JSON data point
                        data_point = {
                            "measurement": "your_measurement_name",
                            "time": timestamp,
                            "fields": {}
                        }
                        for i in range(1, len(headers)):
                            data_point["fields"][headers[i]] = row[i]
                        data_points.append(data_point)
                        
                        # Write data points to InfluxDB
                        client.write_points(data_points)
    else:
        print("Failed to fetch data from GitHub:", response.status_code)

# GitHub repository URL
github_repo_url = 'https://github.com/your_username/your_repository/archive/refs/heads/main.zip'

# Upload CSV files from GitHub to InfluxDB
upload_csv_from_github_to_influxdb(github_repo_url)
'''
