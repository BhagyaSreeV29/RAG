import pickle
from azure.storage.blob import BlobServiceClient
import os
from dotenv import load_dotenv

load_dotenv()

# Load from Blob
AZURE_BLOB_CONNECTION_STRING = os.getenv("AZURE_BLOB_CONNECTION_STRING")
CONTAINER_NAME = os.getenv("CONTAINER_NAME")

blob_service = BlobServiceClient.from_connection_string(AZURE_BLOB_CONNECTION_STRING)
container_client = blob_service.get_container_client(CONTAINER_NAME)

# Download embeddings.pkl
blob_client = container_client.get_blob_client("embeddings.pkl")
data = blob_client.download_blob().readall()
embeddings = pickle.loads(data)

print(f"✅ Loaded {len(embeddings)} embeddings")
print("🔍 Sample entry:", embeddings[0].keys())
print("📄 File:", embeddings[0]["name"])
print("📏 Embedding length:", len(embeddings[0]["embedding"]))
