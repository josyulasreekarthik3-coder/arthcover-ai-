from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import tempfile
import os
from groq import Groq

# Load .env only if the file exists (for local use)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import fitz
except ImportError:
    fitz = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    TfidfVectorizer = None
    cosine_similarity = None

app = FastAPI(title="ArthCover AI")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
if not GROQ_KEY:
    GROQ_KEY = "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"

current_pages = []
current_searcher = None

def extract_pages(path):
    if not fitz:
        return []
    try:
        doc = fitz.open(path)
        pages = []
        for i, page in enumerate(doc):
            text = " ".join(page.get_text("text").split())
            if len(text) > 40:
                pages.append({"page": i + 1, "text": text})
        doc.close()
        return pages
    except Exception:
        return []

class Searcher:
    def __init__(self, pages):
        self.pages = pages
        if TfidfVectorizer and pages:
            try:
                self.vec = TfidfVectorizer(stop_words="english", max_features=4000)
                self.matrix = self.vec.fit_transform([p["text"] for p in pages])
            except Exception:
                self.vec = None
        else:
            self.vec = None

    def search(self, q, k=4):
        if not self.vec or not q.strip():
            return []
        try:
            scores = cosine_similarity(self.vec.transform([q]), self.matrix).flatten()
            results = []
            for i in scores.argsort()[::-1][:k]:
                if scores[i] > 0.01:
                    results.append({
                        "page": self.pages[i]["page"],
                        "text": self.pages[i]["text"][:280]
                    })
            return results
        except Exception:
            return []

def call_qwen(prompt):
    if not GROQ_KEY:
        return "API key not set. Please configure GROQ_API_KEY on Render (Environment → GROQ_API_KEY)."
    try:
        client = Groq(api_key=GROQ_KEY)
        response = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=700
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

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
            return {"error": "No readable text found in the PDF."}
        current_pages = pages
        current_searcher = Searcher(pages)
        return {"status": "success", "pages": len(pages)}
    except Exception as e:
        return {"error": str(e)}

@app.post("/chat")
def chat(data: dict):
    question = data.get("question", "").strip()
    if not question:
        return {"answer": "Please type a question."}
    hits = current_searcher.search(question) if current_searcher else []
    context = "\n\n".join([f"Page {h['page']}: {h['text']}" for h in hits]) or "No relevant content found in the policy."
    prompt = f"""You are ArthCover AI, an insurance policy assistant.
Answer only using the policy excerpts below. Cite page numbers when possible.
If the answer is not in the policy, clearly say so.

Policy excerpts:
{context}

Question: {question}

Answer:"""
    return {"answer": call_qwen(prompt)}

@app.post("/coverage-check")
def coverage_check(data: dict):
    incident = data.get("incident", "").strip()
    if not incident:
        return {"result": "Please describe the incident."}
    hits = current_searcher.search(incident) if current_searcher else []
    context = "\n\n".join([f"Page {h['page']}: {h['text']}" for h in hits]) or "No relevant content found."
    prompt = f"""You are ArthCover AI.
Based only on the policy text, decide if the incident appears Covered, Not Covered, or Partially Covered.
Mention the page number when possible. Be clear and short.

Incident: {incident}

Policy excerpts:
{context}

Response:"""
    return {"result": call_qwen(prompt)}

@app.post("/claim-assistant")
def claim_assistant(data: dict):
    description = data.get("description", "").strip()
    if not description:
        return {"result": "Please describe what happened."}
    hits = current_searcher.search(description or "claim documents required") if current_searcher else []
    context = "\n\n".join([f"Page {h['page']}: {h['text']}" for h in hits]) or "No relevant content found."
    prompt = f"""You are ArthCover AI Claim Assistant.
Based only on the policy text, provide:

1. Short analysis of the incident
2. List of required documents (bullet points)
3. A short draft claim letter

Keep it practical and clear. Mention page numbers where useful.

Incident: {description}

Policy excerpts:
{context}

Response:"""
    return {"result": call_qwen(prompt)}

@app.post("/validate-documents")
def validate_documents(data: dict):
    docs = data.get("documents", "").strip()
    if not docs:
        return {"result": "Please list the documents you already have."}
    hits = current_searcher.search("documents required claim form") if current_searcher else []
    context = " ".join([h["text"][:180] for h in hits]) or "No claim document information found."
    prompt = f"""You are ArthCover AI.
User already has these documents: {docs}

Policy information: {context}

Tell the user which important documents may still be missing. Be brief and practical."""
    return {"result": call_qwen(prompt)}

@app.post("/recommendations")
def recommendations():
    if not current_searcher:
        return {"result": "Please upload a policy first to get recommendations."}
    hits = current_searcher.search("benefits coverage exclusions waiting period")
    context = " ".join([h["text"][:150] for h in hits[:3]])
    prompt = f"""Based on this insurance policy text, give 2 or 3 short, practical recommendations for the user.
Policy text: {context}"""
    return {"result": call_qwen(prompt)}

@app.get("/help")
def help_support():
    return {
        "result": """Help & Support – ArthCover AI

1. Go to My Policies and upload your insurance PDF
2. Use Ask AI Assistant to ask any policy question
3. Use Coverage Check to verify an incident
4. Use Claims to get required documents and a draft letter
5. Use Documents to check what papers you still need

All answers are based only on your uploaded policy and may include page numbers for verification."""
    }

@app.get("/settings")
def settings():
    loaded = "Yes" if current_searcher else "No"
    key_status = "Set" if GROQ_KEY else "Not Set"
    return {
        "result": f"""Settings – ArthCover AI

Theme: Light Green
AI Status: {key_status}
Policy Loaded: {loaded}
Citations: Enabled
Mode: Real-time"""
    }

@app.get("/dashboard-stats")
def dashboard_stats():
    return {
        "policies_count": 1 if current_searcher else 0,
        "status": "Ready" if current_searcher else "Upload a policy"
    }

@app.get("/ai-insights")
def ai_insights():
    if not current_searcher:
        return {"insight": "Upload a policy to get personalized insights about coverage and claims."}
    hits = current_searcher.search("waiting period exclusions coverage benefits")
    context = " ".join([h["text"][:120] for h in hits[:2]])
    prompt = f"Give one short, useful insight about this insurance policy in simple language:\n{context}"
    return {"insight": call_qwen(prompt)}