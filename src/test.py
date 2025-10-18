import os
from dotenv import load_dotenv
from azure.storage.blob import BlobServiceClient

# Load env
load_dotenv()

AZURE_BLOB_CONNECTION_STRING = os.getenv("AZURE_BLOB_CONNECTION_STRING")
CONTAINER_NAME = os.getenv("CONTAINER_NAME")

# Connect
blob_service = BlobServiceClient.from_connection_string(AZURE_BLOB_CONNECTION_STRING)
container_client = blob_service.get_container_client(CONTAINER_NAME)

print(f"📦 Listing blobs in container: {CONTAINER_NAME}")
for blob in container_client.list_blobs():
    print("-", blob.name)
