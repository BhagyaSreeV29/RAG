import os
import io
import pickle
import re
from dotenv import load_dotenv
from openai import AzureOpenAI
from azure.storage.blob import BlobServiceClient
from PyPDF2 import PdfReader
import tiktoken  # for token counting

# Load environment variables
load_dotenv()

# Azure OpenAI config
AZURE_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_API_VERSION = "2023-07-01-preview"
AZURE_DEPLOYMENT_NAME = os.getenv("AZURE_DEPLOYMENT_NAME")  # embedding deployment name

# Azure Blob Storage config
AZURE_BLOB_CONNECTION_STRING = os.getenv("AZURE_BLOB_CONNECTION_STRING")
CONTAINER_NAME = os.getenv("CONTAINER_NAME")

# Initialize Azure OpenAI client
client = AzureOpenAI(
    api_key=AZURE_KEY,
    api_version=AZURE_API_VERSION,
    azure_endpoint=AZURE_ENDPOINT
)

# Connect to Blob Storage
blob_service = BlobServiceClient.from_connection_string(AZURE_BLOB_CONNECTION_STRING)
container_client = blob_service.get_container_client(CONTAINER_NAME)

# Tokenizer for counting tokens
enc = tiktoken.encoding_for_model("text-embedding-3-large")
MAX_TOKENS = 2000  # safe chunk size
OVERLAP = 200      # overlap tokens between chunks

# ✅ Clean extracted text
def clean_text(text):
    text = re.sub(r'[\x00-\x1F\x7F]', '', text)  # Remove control characters
    text = re.sub(r'<pad>|<EOS>', '', text)      # Remove model tokens
    text = re.sub(r'Figure\s+\d+:.*?(?=\n|$)', '', text)  # Remove figure captions
    text = re.sub(r'\[\d+\]', '', text)          # Remove citation brackets
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Fix missing spaces
    lines = text.splitlines()
    unique_lines = []
    for line in lines:
        if line.strip() and line not in unique_lines:
            unique_lines.append(line)
    text = "\n".join(unique_lines)
    text = re.sub(r'\s+', ' ', text)  # Collapse excessive whitespace
    return text.strip()

def load_documents():
    docs = []
    for blob in container_client.list_blobs():
        if blob.name.endswith(".pdf"):
            try:
                blob_client = container_client.get_blob_client(blob.name)
                data = blob_client.download_blob().readall()
                pdf = PdfReader(io.BytesIO(data))
                text = ""
                for page in pdf.pages:
                    raw = page.extract_text() or ""
                    text += clean_text(raw)
                docs.append({"name": blob.name, "content": text})
            except Exception as e:
                print(f"⚠️ Skipping {blob.name}: {e}")
    return docs

def chunk_text(text, max_tokens=MAX_TOKENS, overlap=OVERLAP):
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk = enc.decode(tokens[start:end])
        chunks.append(chunk)
        start += max_tokens - overlap
    return chunks

def create_embeddings(documents):
    embeddings = []
    for doc in documents:
        chunks = chunk_text(doc["content"])
        for i, chunk in enumerate(chunks):
            chunk_name = f"{doc['name']}_part{i+1}" if len(chunks) > 1 else doc['name']
            try:
                response = client.embeddings.create(
                    model=AZURE_DEPLOYMENT_NAME,
                    input=chunk
                )
                embeddings.append({
                    "name": chunk_name,
                    "embedding": response.data[0].embedding,
                    "content": chunk  # ✅ Enables snippet display
                })
            except Exception as e:
                print(f"⚠️ Failed to embed {chunk_name}: {e}")
    return embeddings

def save_embeddings_to_blob(embeddings, blob_name="embeddings.pkl"):
    pickle_data = pickle.dumps(embeddings)
    blob_client = container_client.get_blob_client(blob_name)
    blob_client.upload_blob(pickle_data, overwrite=True)
    print(f"✅ Saved embeddings to blob: {blob_name}")

if __name__ == "__main__":
    print("📥 Loading documents from Blob...")
    docs = load_documents()
    print(f"📄 Loaded {len(docs)} documents.")

    if docs:
        print("🔍 Creating embeddings...")
        embeddings = create_embeddings(docs)
        print("💾 Saving embeddings to Blob...")
        save_embeddings_to_blob(embeddings)
        print("🎉 Preprocessing complete!")
    else:
        print("⚠️ No documents to process.")