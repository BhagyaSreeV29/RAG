from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_utils import load_embeddings_from_blob, get_k
from prompt_utils import summarize_answer
import re

app = FastAPI(title="RAG API", version="1.0")

# Allow CORS for frontend testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load embeddings at startup
embeddings = load_embeddings_from_blob()
print("✅ Embeddings loaded.")

# Request model
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

# Helper functions
def is_informative(text: str) -> bool:
    citation_count = len(re.findall(r'\[\d+\]', text))
    verb_count = len(re.findall(
        r'\b(is|are|was|were|has|have|does|can|attention|mechanism|used|applied|allows|focus|means|refers)\b',
        text.lower()
    ))
    return verb_count > 3 and citation_count < 5

def clean_text(text: str) -> str:
    text = re.sub(r'[\x00-\x1F\x7F]', '', text)
    text = re.sub(r'<pad>|<EOS>', '', text)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# API endpoint
@app.post("/rag/query")
async def rag_query(request: QueryRequest):
    query = request.query
    top_k = request.top_k

    # Get top documents
    top_docs = get_k(query, embeddings, k=top_k)

    # Filter
    filtered = [doc for doc in top_docs if is_informative(doc.get("content", ""))]
    if not filtered:
        return {"answer": None, "message": "No informative documents found."}

    best_chunk = clean_text(filtered[0].get("content", ""))
    answer = summarize_answer(query, best_chunk)

    return {"answer": answer, "source": filtered[0].get("name", "unknown")}

# Serve simple HTML frontend
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>RAG Chat</title>
        <style>
            body { font-family: Arial, sans-serif; padding: 20px; }
            textarea { width: 100%; height: 100px; }
            button { padding: 10px 20px; margin-top: 10px; }
            #answer { margin-top: 20px; white-space: pre-wrap; }
        </style>
    </head>
    <body>
        <h2>RAG Chat Interface</h2>
        <textarea id="query" placeholder="Type your question here..."></textarea><br>
        <button onclick="sendQuery()">Submit</button>
        <div id="answer"></div>

        <script>
            async function sendQuery() {
                const query = document.getElementById("query").value;
                if (!query) return alert("Please type a question.");

                const response = await fetch("/rag/query", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ query: query })
                });

                const data = await response.json();
                if(data.answer){
                    document.getElementById("answer").innerText = "Answer: " + data.answer + "\\n\\nSource: " + data.source;
                } else {
                    document.getElementById("answer").innerText = data.message;
                }
            }
        </script>
    </body>
    </html>
    """
    return html_content
