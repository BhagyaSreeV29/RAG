import os
import re
from dotenv import load_dotenv
from openai import AzureOpenAI
from rag_utils import load_embeddings_from_blob, get_k

# Load environment variables
load_dotenv()
AZURE_CHAT_DEPLOYMENT = os.getenv("AZURE_CHAT_DEPLOYMENT")
AZURE_KEY = os.getenv("AZURE_CHAT_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_CHAT_ENDPOINT")
AZURE_API_VERSION = os.getenv("AZURE_API_VERSION")

# Initialize Azure OpenAI client
client = AzureOpenAI(
    api_key=AZURE_KEY,
    azure_endpoint=AZURE_ENDPOINT,
    api_version=AZURE_API_VERSION
)

# Filter out noisy or citation-heavy chunks
def is_informative(text):
    citation_count = len(re.findall(r'\[\d+\]', text))
    verb_count = len(re.findall(r'\b(is|are|was|were|has|have|does|can|attention|mechanism|used|applied|allows|focus|means|refers)\b', text.lower()))
    return verb_count > 3 and citation_count < 5

# Clean formatting artifacts
def clean_text(text):
    text = re.sub(r'[\x00-\x1F\x7F]', '', text)
    text = re.sub(r'<pad>|<EOS>', '', text)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Summarize the best chunk into a concise answer
def summarize_answer(query, context):
    prompt = f"""Answer the following question clearly and concisely based only on the context below.

Question: {query}

Context: {context}

Answer:"""
    response = client.chat.completions.create(
        model=AZURE_CHAT_DEPLOYMENT,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()

# Interactive chat loop
def interactive_chat(embeddings, top_k=5):
    print("💬 Enter 'exit' to quit the chat.")
    while True:
        query = input("\nYour question: ")
        if query.lower() in ["exit", "quit"]:
            print("👋 Exiting chat.")
            break

        top_docs = get_k(query, embeddings, k=top_k)
        filtered = [doc for doc in top_docs if is_informative(doc.get("content", ""))]

        if not filtered:
            print("\n🤖 Sorry, I couldn't find a good answer in the documents.\n")
            continue

        best_chunk = clean_text(filtered[0].get("content", ""))
        answer = summarize_answer(query, best_chunk)
        print(f"\n🤖 Answer:\n{answer}\n")

# Entry point
if __name__ == "__main__":
    embeddings = load_embeddings_from_blob()
    print("✅ Embeddings loaded. You can now start chatting.")
    interactive_chat(embeddings)