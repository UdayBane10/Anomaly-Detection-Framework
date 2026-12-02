'''
import os
import requests
import pandas as pd
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

def fetch_csv_files_from_github(repo_url, directory_path,token):
    headers = {'Authorization': f'token {token}'}
    response = requests.get(f"{repo_url}/contents/{directory_path}",headers=headers)
    if response.status_code == 200:
        files = [file['name'] for file in response.json() if file['type'] == 'file' and file['name'].endswith('.csv')]
        return files
    else:
        print(f"Failed to fetch CSV files from GitHub. Status code: {response.status_code}")
        return []
    
# GitHub repository details
github_repo_url = 'https://github.com/SahilDhawde/ADIDO_Data'
github_directory_path = 'ADAS_Data/Companion/metric_forecast/changepoint_data'


# Fetch CSV files from GitHub repository
csv_files = fetch_csv_files_from_github(github_repo_url, github_directory_path, github_token)
print(csv_files)


import requests

def check_github_connection(repo_url, auth_token):
    headers = {
        'Authorization': f'token {auth_token}'
    }
    try:
        response = requests.get(repo_url, headers=headers)
        if response.status_code == 200:
            print("Connection successful! You can access the repository.")
        else:
            print(f"Failed to connect. Status code: {response.status_code}")
    except requests.exceptions.RequestException as e:
        print("An error occurred:", e)

# Example usage:
repository_url = "https://github.com/SahilDhawde/ADIDO_Data"


check_github_connection(repository_url, authentication_token)

'''
from github import Github
import requests
from github.GithubException import UnknownObjectException

# Replace these variables with your GitHub username and personal access token
github_username = "SahilDhawde"


# Create a GitHub instance using your personal access token
g = Github(github_token)

# Replace 'owner' with the username of the repository owner and 'repo' with the repository name
repository = g.get_repo("SahilDhawde/ADIDO_Data")

# Print some basic information about the repository
print("Repository Name:", repository.full_name)
print("Description:", repository.description)
print("Default Branch:", repository.default_branch)

# List branches in the repository
print("\nBranches:")
for branch in repository.get_branches():
    print(branch.name)

try:
    # Get the repository
    repository = g.get_repo("SahilDhawde/ADIDO_Data")

    # Replace 'path/to/your/file.csv' with the path to the CSV file in the repository
    file_path = "ADAS_Data/Companion/metric_forecast/changepoint_data/changepoint_data_0_from2019-01-01to2019-01-31_7848.csv"

    try:
        # Get the file directly using its path
        file_contents = repository.get_contents(file_path)

        # Get the content of the file
        file_content = file_contents.decoded_content.decode('utf-8')

        # Print the content of the file
        print("File Content:")
        print(file_content)

    except Exception as e:
        
        print(f"Error accessing repository: {e}")
        
    try:
        # Get the contents of the CSV file
        file_contents = repository.get_contents(file_path)

        # Download the CSV file
        response = requests.get(file_contents.download_url)

        # Save the CSV file locally
        with open("downloaded_csv.csv", "wb") as file:
            file.write(response.content)

        print("File downloaded successfully.")
    except UnknownObjectException as e: 
        if e.status == 404:
            print(f"Error: File '{file_path}' not found in the repository.")
        else:
            print(f"Error downloading file: {e}")
    except Exception as e:
        print(f"Error downloading file: {e}")
except Exception as e:
    print(f"Error accessing repository: {e}")

    
'''
print("\nFiles in the repository:")
contents = repository.get_contents("")
while contents:
    file_content = contents.pop(0)
    if file_content.type == "dir":
        contents.extend(repository.get_contents(file_content.path))
    else:
        print(file_content.path)
'''
