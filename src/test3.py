import os
import pickle
from dotenv import load_dotenv
from openai import AzureOpenAI
from azure.storage.blob import BlobServiceClient
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables
load_dotenv()

# ---------------------------
# Print all key environment variables for verification
# ---------------------------
env_vars = [
    "AZURE_KEY",
    "AZURE_OPENAI_KEY",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_DEPLOYMENT_NAME",
    "AZURE_EMBEDDING_DEPLOYMENT",
    "AZURE_CHAT_DEPLOYMENT",
    "AZURE_BLOB_CONNECTION_STRING",
    "CONTAINER_NAME",
    "EMBEDDINGS_BLOB_NAME"
]

print("🔑 Checking environment variables...")
for var in env_vars:
    print(f"{var} = {os.getenv(var)}")