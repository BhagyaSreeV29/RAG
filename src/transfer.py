import os
import json
from googleapiclient.discovery import build
from google.oauth2.service_account import Credentials
from azure.storage.blob import BlobServiceClient

print("==== Script started ====")

# ----------------------------
# Step 1: Load Google Service Account JSON
# ----------------------------
SERVICE_ACCOUNT_FILE = 'config/google_service_account.json'
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']

print("Loading Google service account credentials...")
creds = Credentials.from_service_account_file(SERVICE_ACCOUNT_FILE, scopes=SCOPES)
print("Google credentials loaded successfully!")

# ----------------------------
# Step 2: Connect to Google Drive API
# ----------------------------
print("Connecting to Google Drive API...")
service = build('drive', 'v3', credentials=creds)
print("Connected to Google Drive!")

# ----------------------------
# Step 3: Specify Google Drive folder ID
# ----------------------------
FOLDER_ID = '1tBu4tnx1Y7vLSmJAF5UNoJFJxLL6ssTt'
print(f"Using Google Drive folder ID: {FOLDER_ID}")

# ----------------------------
# Step 4: List all files in the folder
# ----------------------------
print("Listing files in Google Drive folder...")
results = service.files().list(
    q=f"'{FOLDER_ID}' in parents and trashed=false",
    pageSize=1000,  # Increase if you have many files
    fields="files(id, name)"
).execute()

files = results.get('files', [])
if not files:
    print("No files found in the folder!")
else:
    print(f"Found {len(files)} file(s) in Google Drive folder:")
    for file in files:
        print(f" - {file['name']} ({file['id']})")

# ----------------------------
# Step 5: Load Azure Blob Storage config
# ----------------------------
print("Loading Azure Blob Storage config...")
with open('config/azure_config.json') as f:
    azure_config = json.load(f)

connection_string = azure_config['connection_string']
container_name = azure_config['container_name']
print(f"Azure container: {container_name}")

# ----------------------------
# Step 6: Connect to Azure Blob Storage
# ----------------------------
print("Connecting to Azure Blob Storage...")
blob_service_client = BlobServiceClient.from_connection_string(connection_string)
container_client = blob_service_client.get_container_client(container_name)
print("Connected to Azure Blob Storage!")

# ----------------------------
# Step 7: Upload each file
# ----------------------------
if files:
    print("Starting upload to Azure Blob Storage...")
    for file in files:
        file_id = file['id']
        file_name = file['name']
        print(f"Processing file: {file_name}")

        # Download file content from Google Drive
        request = service.files().get_media(fileId=file_id)
        file_data = request.execute()
        print(f"Downloaded {file_name} from Google Drive.")

        # Upload to Azure Blob Storage
        blob_client = container_client.get_blob_client(file_name)
        blob_client.upload_blob(file_data, overwrite=True)
        print(f"Uploaded {file_name} to Azure Blob Storage.")

    print("All files uploaded successfully!")
else:
    print("No files to upload.")

print("==== Script finished ====")
