import os
import pickle
from dotenv import load_dotenv
from openai import AzureOpenAI
from azure.storage.blob import BlobServiceClient
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

AZURE_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
AZURE_CHAT_DEPLOYMENT = os.getenv("AZURE_CHAT_DEPLOYMENT")  # optional for chat
AZURE_BLOB_CONNECTION_STRING = os.getenv("AZURE_BLOB_CONNECTION_STRING")
CONTAINER_NAME = os.getenv("CONTAINER_NAME")
EMBEDDINGS_BLOB_NAME = os.getenv("EMBEDDINGS_BLOB_NAME", "embeddings.pkl")

# -----------------------------
# Initialize Azure OpenAI client
# -----------------------------
client = AzureOpenAI(
    api_key=AZURE_KEY,
    azure_endpoint=AZURE_ENDPOINT,
    api_version=AZURE_API_VERSION
)

# -----------------------------
# Connect to Azure Blob Storage
# -----------------------------
blob_service = BlobServiceClient.from_connection_string(AZURE_BLOB_CONNECTION_STRING)
container_client = blob_service.get_container_client(CONTAINER_NAME)

# -----------------------------
# Load embeddings from blob
# -----------------------------
def load_embeddings_from_blob(blob_name=EMBEDDINGS_BLOB_NAME):
    blob_client = container_client.get_blob_client(blob_name)
    data = blob_client.download_blob().readall()
    embeddings = pickle.loads(data)
    print(f"✅ Loaded {len(embeddings)} embeddings from blob '{blob_name}'")
    if embeddings:
        print(f"🔍 Sample entry keys: {embeddings[0].keys()}")
        print(f"📄 Sample file: {embeddings[0]['name']}")
        print(f"📏 Embedding length: {len(embeddings[0]['embedding'])}")
    return embeddings

# -----------------------------
# Embed a new query
# -----------------------------
def embed_query(text):
    response = client.embeddings.create(
        model=AZURE_EMBEDDING_DEPLOYMENT,
        input=text
    )
    return response.data[0].embedding

# -----------------------------
# Get top-k similar documents
# -----------------------------
def get_top_k_documents(query_embedding, embeddings, k=5):
    all_embeddings = [e["embedding"] for e in embeddings]
    similarities = cosine_similarity([query_embedding], all_embeddings)[0]
    top_k_indices = np.argsort(similarities)[::-1][:k]
    top_docs = [embeddings[i] for i in top_k_indices]
    
    print(f"\n📝 Retrieved top {k} relevant chunks:\n")
    for i, idx in enumerate(top_k_indices, start=1):
        doc = embeddings[idx]
        content = doc.get('content', '[No content available]')
        print(f"{i}.\n{content}\n{'-'*80}\n")
    
    return top_docs

# -----------------------------
# High-level function: query -> top-k documents
# -----------------------------
def get_k(query, embeddings, k=5):
    print(f"💬 Processing query: {query}")
    query_emb = embed_query(query)
    top_docs = get_top_k_documents(query_emb, embeddings, k)
    return top_docs

# -----------------------------
# Optional: test run
# -----------------------------
if __name__ == "__main__":
    embeddings = load_embeddings_from_blob()
    query = "Explain machine learning optimization methods"
    top_docs = get_k(query, embeddings, k=3)
    print("\nTop documents for query:\n")
    for i, doc in enumerate(top_docs, start=1):
        content = doc.get("content", "[No content available]")
        print(f"{i}.\n{content}\n{'-'*80}\n")