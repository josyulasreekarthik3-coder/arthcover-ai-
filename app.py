from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import tempfile
import os
from groq import Groq

try:
    import fitz
except:
    fitz = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except:
    TfidfVectorizer = None
    cosine_similarity = None

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# PUT YOUR GROQ KEY HERE
GROQ_KEY = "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"

current_pages = []
current_searcher = None

def extract_pages(path):
    if not fitz:
        return []
    try:
        doc = fitz.open(path)
        pages = [{"page": i+1, "text": " ".join(p.get_text("text").split())}
                 for i, p in enumerate(doc) if len(p.get_text("text").strip()) > 40]
        doc.close()
        return pages
    except:
        return []

class Searcher:
    def __init__(self, pages):
        self.pages = pages
        if TfidfVectorizer and pages:
            try:
                self.vec = TfidfVectorizer(stop_words="english", max_features=3000)
                self.matrix = self.vec.fit_transform([p["text"] for p in pages])
            except:
                self.vec = None
        else:
            self.vec = None

    def search(self, q, k=3):
        if not self.vec or not q.strip():
            return []
        try:
            scores = cosine_similarity(self.vec.transform([q]), self.matrix).flatten()
            return [{"page": self.pages[i]["page"], "text": self.pages[i]["text"][:250]}
                    for i in scores.argsort()[::-1][:k] if scores[i] > 0.01]
        except:
            return []

def ask_ai(prompt):
    if not GROQ_KEY or "YOUR_KEY" in GROQ_KEY:
        return "Please put your Groq API key in app.py"

    client = Groq(api_key=GROQ_KEY)

    # Qwen models only (tried in order)
    models = [
        "qwen/qwen3-32b",
        "qwen/qwen2.5-32b",
        "qwen/qwen2.5-72b",
        "qwen2.5-32b-instruct"
    ]

    last_error = None
    for model_name in models:
        try:
            r = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=700
            )
            return r.choices[0].message.content
        except Exception as e:
            last_error = str(e)
            continue

    return f"Error: {last_error}"

@app.get("/")
def home():
    return FileResponse("index.html")

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    global current_pages, current_searcher
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(await file.read())
            path = tmp.name
        pages = extract_pages(path)
        os.unlink(path)
        if not pages:
            return {"error": "No text found in PDF"}
        current_pages = pages
        current_searcher = Searcher(pages)
        return {"status": "success", "pages": len(pages)}
    except Exception as e:
        return {"error": str(e)}

@app.post("/chat")
def chat(data: dict):
    q = data.get("question", "")
    hits = current_searcher.search(q) if current_searcher else []
    context = "\n\n".join([f"Page {h['page']}: {h['text']}" for h in hits]) or "No policy content found."
    prompt = f"Answer from this policy text only. Cite pages if possible.\n\n{context}\n\nQuestion: {q}"
    return {"answer": ask_ai(prompt)}

@app.post("/coverage-check")
def coverage_check(data: dict):
    incident = data.get("incident", "")
    hits = current_searcher.search(incident) if current_searcher else []
    context = "\n\n".join([f"Page {h['page']}: {h['text']}" for h in hits]) or "No content."
    prompt = f"Incident: {incident}\n\nPolicy:\n{context}\n\nIs it Covered / Not Covered / Partially Covered? Cite page."
    return {"result": ask_ai(prompt)}

@app.post("/claim-assistant")
def claim_assistant(data: dict):
    desc = data.get("description", "")
    hits = current_searcher.search(desc or "claim documents") if current_searcher else []
    context = "\n\n".join([f"Page {h['page']}: {h['text']}" for h in hits]) or "No content."
    prompt = f"Incident: {desc}\n\nPolicy:\n{context}\n\n1. Short analysis\n2. Required documents\n3. Draft claim letter"
    return {"result": ask_ai(prompt)}

@app.post("/validate-documents")
def validate_documents(data: dict):
    docs = data.get("documents", "")
    hits = current_searcher.search("documents required claim") if current_searcher else []
    context = " ".join([h["text"][:150] for h in hits]) or "No content."
    prompt = f"User has: {docs}\nPolicy info: {context}\nWhat documents may be missing?"
    return {"result": ask_ai(prompt)}

@app.post("/recommendations")
def recommendations():
    if not current_searcher:
        return {"result": "Upload a policy first."}
    hits = current_searcher.search("benefits coverage exclusions")
    context = " ".join([h["text"][:120] for h in hits[:2]])
    return {"result": ask_ai(f"Give 2 short recommendations:\n{context}")}

@app.get("/help")
def help_support():
    return {"result": "1. Upload policy\n2. Ask questions\n3. Check coverage\n4. Prepare claim\n5. Validate documents"}

@app.get("/settings")
def settings():
    return {"result": f"AI: {'Ready' if GROQ_KEY and 'YOUR_KEY' not in GROQ_KEY else 'Key missing'}\nPolicy: {'Loaded' if current_searcher else 'Not loaded'}"}

@app.get("/dashboard-stats")
def dashboard_stats():
    return {
        "policies_count": 1 if current_searcher else 0,
        "status": "Ready" if current_searcher else "Upload a policy"
    }