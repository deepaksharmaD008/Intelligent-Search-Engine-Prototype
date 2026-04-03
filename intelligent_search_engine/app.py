# ============================================================
#  Intelligent Search Engine Prototype
#  Topic 59 — Information Retrieval | AI Technique: TF-IDF
#  Tools: Python, Flask, scikit-learn
# ============================================================

import os
import re
import math
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ---------- App Configuration ----------
app = Flask(__name__)
app.secret_key = "search_engine_secret_key"

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "documents")
ALLOWED_EXTENSIONS = {"txt", "pdf"}
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB max upload

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------- Global Index ----------
# We keep a simple in-memory index: {filename: full_text}
document_index = {}


# ============================================================
#  Helper Functions
# ============================================================

def allowed_file(filename):
    """Check if uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_documents():
    """
    Load all .txt documents from the documents/ folder into memory.
    (PDF support kept simple — reads raw bytes preview for demo.)
    """
    global document_index
    document_index = {}
    for fname in os.listdir(UPLOAD_FOLDER):
        fpath = os.path.join(UPLOAD_FOLDER, fname)
        if fname.endswith(".txt"):
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                document_index[fname] = f.read()
        elif fname.endswith(".pdf"):
            # Basic PDF text extraction without extra libs
            try:
                with open(fpath, "rb") as f:
                    raw = f.read().decode("latin-1", errors="ignore")
                # Extract plain strings from raw PDF bytes (very basic)
                text = re.sub(r"[^\x20-\x7E\n]", " ", raw)
                document_index[fname] = text[:5000]  # cap for demo
            except Exception:
                document_index[fname] = f"[Could not extract text from {fname}]"


def highlight_keywords(text, query_words):
    """
    Wrap each occurrence of a query word in a <mark> tag.
    Case-insensitive.
    """
    for word in query_words:
        pattern = re.compile(re.escape(word), re.IGNORECASE)
        text = pattern.sub(lambda m: f'<mark>{m.group(0)}</mark>', text)
    return text


def get_snippet(text, query_words, window=80):
    """
    Return a short snippet of text around the first keyword match.
    Falls back to the first 200 characters if no match found.
    """
    text_lower = text.lower()
    for word in query_words:
        idx = text_lower.find(word.lower())
        if idx != -1:
            start = max(0, idx - window)
            end = min(len(text), idx + window + len(word))
            snippet = ("..." if start > 0 else "") + text[start:end] + ("..." if end < len(text) else "")
            return snippet
    return text[:200] + "..."


def remove_stopwords(text):
    """Simple stopword removal using a hardcoded common-word list."""
    stopwords = {
        "a", "an", "the", "is", "it", "in", "on", "at", "to", "for",
        "of", "and", "or", "but", "not", "with", "this", "that", "are",
        "was", "be", "as", "by", "from", "we", "you", "i", "he", "she",
        "they", "have", "has", "had", "do", "does", "did", "so", "if"
    }
    words = text.lower().split()
    return [w for w in words if w not in stopwords and w.isalpha()]


def search_documents(query):
    """
    Core search function using TF-IDF + cosine similarity.
    Returns a ranked list of result dicts.
    """
    load_documents()

    if not document_index:
        return []

    # Prepare corpus
    filenames = list(document_index.keys())
    corpus = list(document_index.values())

    # Clean query — lowercase, remove stopwords
    clean_words = remove_stopwords(query)
    clean_query = " ".join(clean_words) if clean_words else query.lower()

    # TF-IDF vectorisation
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
        query_vec = vectorizer.transform([clean_query])
    except ValueError:
        # Vocabulary empty — fall back to simple keyword matching
        return keyword_fallback(query, filenames, corpus)

    # Cosine similarity scores
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    results = []
    for i, score in enumerate(scores):
        if score > 0:
            raw_text = corpus[i]
            snippet = get_snippet(raw_text, clean_words or [query])
            highlighted_snippet = highlight_keywords(snippet, clean_words or [query])
            results.append({
                "filename": filenames[i],
                "score": round(float(score) * 100, 2),   # as percentage
                "snippet": highlighted_snippet,
                "word_count": len(raw_text.split()),
            })

    # Sort by descending relevance score
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def keyword_fallback(query, filenames, corpus):
    """Simple keyword frequency match when TF-IDF fails."""
    query_words = query.lower().split()
    results = []
    for fname, text in zip(filenames, corpus):
        text_lower = text.lower()
        freq = sum(text_lower.count(w) for w in query_words)
        if freq > 0:
            snippet = get_snippet(text, query_words)
            results.append({
                "filename": fname,
                "score": float(freq),
                "snippet": highlight_keywords(snippet, query_words),
                "word_count": len(text.split()),
            })
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


# ============================================================
#  Routes
# ============================================================

@app.route("/")
def index():
    """Homepage — shows search bar and list of indexed documents."""
    load_documents()
    doc_list = list(document_index.keys())
    return render_template("index.html", doc_list=doc_list)


@app.route("/search")
def search():
    """Handle search queries and return ranked results."""
    query = request.args.get("query", "").strip()
    if not query:
        flash("Please enter a search term.", "warning")
        return redirect(url_for("index"))

    results = search_documents(query)
    return render_template(
        "results.html",
        query=query,
        results=results,
        result_count=len(results),
    )


@app.route("/upload", methods=["GET", "POST"])
def upload():
    """Upload a new document (.txt or .pdf)."""
    if request.method == "POST":
        if "file" not in request.files:
            flash("No file selected.", "danger")
            return redirect(request.url)

        file = request.files["file"]
        if file.filename == "":
            flash("No file chosen.", "danger")
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(save_path)
            flash(f'"{filename}" uploaded and indexed successfully!', "success")
            return redirect(url_for("index"))
        else:
            flash("Only .txt and .pdf files are allowed.", "danger")
            return redirect(request.url)

    return render_template("upload.html")


# ============================================================
#  Entry Point
# ============================================================
if __name__ == "__main__":
    print("=" * 55)
    print("  Intelligent Search Engine Prototype")
    print("  Running at http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=True)
