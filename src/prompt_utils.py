import os
from dotenv import load_dotenv
from openai import AzureOpenAI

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

def summarize_answer(query, context):
    """
    Summarize the best chunk into a concise answer using Azure OpenAI.
    """
    prompt = f"""Answer the following question clearly and concisely based only on the context below.

Question: {query}

Context: {context}

Answer:"""

    response = client.chat.completions.create(
        model=AZURE_CHAT_DEPLOYMENT,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()
