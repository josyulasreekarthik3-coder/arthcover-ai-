from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from dotenv import load_dotenv
import base64
import re
import tempfile
import os
from groq import Groq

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

load_dotenv()

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# The key comes from .env (your computer) or Environment (Render). Never paste it here.
GROQ_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_KEY = GROQ_KEY.replace("GROQ_API_KEY=", "").strip().strip("\"'").strip()
TEXT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"

IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}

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
    except Exception:
        return []


def read_image(data, mime):
    """Turns a photo of a policy page into text."""
    client = Groq(api_key=GROQ_KEY)
    encoded = base64.b64encode(data).decode()
    r = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "Copy all the text in this insurance document image. Return only the text."},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
            ],
        }],
        temperature=0,
        max_completion_tokens=4000,
    )
    text = r.choices[0].message.content or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return " ".join(text.split())


class Searcher:
    def __init__(self, pages):
        self.pages = pages
        if TfidfVectorizer and pages:
            try:
                self.vec = TfidfVectorizer(stop_words="english", max_features=3000)
                self.matrix = self.vec.fit_transform([p["text"] for p in pages])
            except Exception:
                self.vec = None
        else:
            self.vec = None

    def search(self, q, k=3):
        if not self.vec or not q.strip():
            return []
        try:
            scores = cosine_similarity(self.vec.transform([q]), self.matrix).flatten()
            # 1500 characters per page, so the AI sees more than the first few lines
            return [{"page": self.pages[i]["page"], "text": self.pages[i]["text"][:1500]}
                    for i in scores.argsort()[::-1][:k] if scores[i] > 0.01]
        except Exception:
            return []


def ask_ai(prompt):
    if not GROQ_KEY:
        return "API key not set. Add GROQ_API_KEY to .env or to Render's Environment."
    try:
        client = Groq(api_key=GROQ_KEY)
        r = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_completion_tokens=2000,
            reasoning_effort="low",
        )
        return r.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    global current_pages, current_searcher
    try:
        data = await file.read()
        ext = os.path.splitext(file.filename or "")[1].lower()

        if ext in IMAGE_TYPES:
            if len(data) > 3 * 1024 * 1024:
                return {"error": "Image too large. Use one under 3 MB."}
            text = read_image(data, IMAGE_TYPES[ext])
            pages = [{"page": 1, "text": text}] if text else []
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(data)
                path = tmp.name
            pages = extract_pages(path)
            os.unlink(path)

        if not pages:
            return {"error": "No text found in the file"}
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
    context = " ".join([h["text"] for h in hits]) or "No content."
    prompt = f"User has: {docs}\nPolicy info: {context}\nWhat documents may be missing?"
    return {"result": ask_ai(prompt)}


@app.post("/recommendations")
def recommendations():
    if not current_searcher:
        return {"result": "Upload a policy first."}
    hits = current_searcher.search("benefits coverage exclusions")
    context = " ".join([h["text"] for h in hits[:2]])
    return {"result": ask_ai(f"Give 2 short recommendations:\n{context}")}


@app.get("/help")
def help_support():
    return {"result": "1. Upload policy\n2. Ask questions\n3. Check coverage\n4. Prepare claim\n5. Validate documents"}


@app.get("/settings")
def settings():
    return {"result": f"AI: {'Ready' if GROQ_KEY else 'Key missing'}\nPolicy: {'Loaded' if current_searcher else 'Not loaded'}"}


@app.get("/dashboard-stats")
def dashboard_stats():
    return {
        "policies_count": 1 if current_searcher else 0,
        "status": "Ready" if current_searcher else "Upload a policy"
    }