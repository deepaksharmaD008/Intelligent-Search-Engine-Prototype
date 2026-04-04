# 🔍 Intelligent Search Engine Prototype
### Topic 59 — AI Mini Project | Information Retrieval | TF-IDF

---

## 📌 Project Overview
A Flask-based smart document search system that indexes uploaded text documents and returns **ranked results using TF-IDF + Cosine Similarity**.

**AI Technique:** Information Retrieval  
**Representation:** Inverted Indexing + TF-IDF Vectorization  
**Tools:** Python, Flask, scikit-learn

---

## 🗂️ File Structure
```
intelligent_search_engine/
├── app.py                     ← Main Flask application
├── requirements.txt           ← Python dependencies
├── README.md                  ← This file
├── templates/
│   ├── base.html              ← Shared layout (navbar, footer)
│   ├── index.html             ← Homepage with search bar
│   ├── results.html           ← Search results page
│   └── upload.html            ← Document upload page
├── static/
│   └── style.css              ← Custom CSS + animations
└── documents/                 ← Document store (auto-indexed)
    ├── machine_learning.txt
    ├── climate_change.txt
    ├── neural_networks.txt
    ├── python_programming.txt
    └── information_retrieval.txt
```

---

## ⚙️ Setup & Run (VS Code)

### Step 1 — Open project folder in VS Code
```
File → Open Folder → select intelligent_search_engine/
```

### Step 2 — Create a virtual environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Run the app
```bash
python app.py
```

### Step 5 — Open in browser
```
http://127.0.0.1:5000
```

---

## 🔎 Features
| Feature | Description |
|---------|-------------|
| 🔍 Search bar | Full-text search across all indexed documents |
| 📄 Upload docs | Upload .txt or .pdf files — auto-indexed |
| 📊 TF-IDF ranking | Results sorted by cosine similarity score |
| ✨ Keyword highlight | Matched terms highlighted in yellow |
| 📋 Snippet preview | Context snippet from matched document |
| 🛑 Stopword removal | Common words filtered before ranking |
| 📱 Responsive UI | Bootstrap 5 — works on mobile & desktop |

---

## 🧪 Sample Searches to Try
- `machine learning` — returns ML and neural network docs
- `climate` — returns climate change document
- `TF-IDF` — returns information retrieval document
- `python flask` — returns python programming document
- `deep learning neural` — returns neural network document

---

## 📚 How TF-IDF Works
1. Documents are loaded and tokenized
2. TfidfVectorizer builds a term-document matrix
3. Query is vectorized in the same space
4. Cosine similarity computes relevance of each document
5. Results ranked by score (highest = most relevant)

---

## 🧩 Dependencies
- **Flask** — Web framework
- **scikit-learn** — TF-IDF vectorization & cosine similarity
- **NumPy** — Numerical operations
- **Werkzeug** — Secure file uploads

No NLTK required — stopword removal is built-in!

---

*Beginner-friendly | Well-commented code | Easy to extend*
