import os
import pickle
from dotenv import load_dotenv
from azure.storage.blob import BlobServiceClient

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

AZURE_BLOB_CONNECTION_STRING = os.getenv("AZURE_BLOB_CONNECTION_STRING")
CONTAINER_NAME = os.getenv("CONTAINER_NAME")
EMBEDDINGS_BLOB_NAME = os.getenv("EMBEDDINGS_BLOB_NAME", "embeddings.pkl")

# -----------------------------
# Connect to Azure Blob
# -----------------------------
blob_service = BlobServiceClient.from_connection_string(AZURE_BLOB_CONNECTION_STRING)
container_client = blob_service.get_container_client(CONTAINER_NAME)
blob_client = container_client.get_blob_client(EMBEDDINGS_BLOB_NAME)

# -----------------------------
# Download and load embeddings
# -----------------------------
print(f"📥 Downloading embeddings from blob '{EMBEDDINGS_BLOB_NAME}'...")
data = blob_client.download_blob().readall()
embeddings = pickle.loads(data)
print(f"✅ Loaded {len(embeddings)} embeddings.\n")

# -----------------------------
# Check content in each embedding
# -----------------------------
for i, emb in enumerate(embeddings[:10], start=1):  # check first 10 for quick test
    print(f"Embedding {i}:")
    print(f" - name: {emb.get('name')}")
    print(f" - has 'embedding': {'✅' if 'embedding' in emb else '❌'}")
    print(f" - has 'content': {'✅' if 'content' in emb else '❌'}\n")
