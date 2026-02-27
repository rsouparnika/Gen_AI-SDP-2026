# 🤖 Mini Project 1 — Chat with a PDF (Naive RAG)

No paid API. No GPU needed. Runs 100% on your laptop CPU.

---

## 📁 Folder Structure

```
naive_rag_project/
├── main.py            ← main script (all the RAG logic)
├── requirements.txt   ← Python dependencies
├── README.md          ← this file
└── your_doc.pdf       ← PUT YOUR PDF HERE
```

---

## ⚙️ Setup (do this once)

### Step 1 — Create a virtual environment (recommended)
```bash
python -m venv rag_env
source rag_env/bin/activate        # Mac/Linux
rag_env\Scripts\activate           # Windows
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```
> First install will download ~1 GB of models. Do it on WiFi!

---

## ▶️ How to Run

Put any PDF in the project folder, then:

```bash
python main.py --pdf your_doc.pdf
```

### Optional flags:
```bash
python main.py --pdf your_doc.pdf --chunk-size 500 --overlap 100 --top-k 3
```

---

## 💬 Example Session

```
============================================================
  🤖 Naive RAG — Chat with your PDF
============================================================

📄 Loading PDF: sample.pdf
   ✅ Loaded 12 pages with text

✂️  Chunking text (size=500, overlap=100)
   ✅ Created 47 chunks

🔢 Loading embedding model: all-MiniLM-L6-v2
   Creating embeddings for 47 chunks...

💾 Storing in ChromaDB...
   ✅ Stored 47 chunks in vector DB

🤖 Loading LLM: google/flan-t5-base
   ✅ LLM ready!

============================================================
  📚 Document indexed! You can now ask questions.
============================================================

❓ Your question: What is the main topic of this document?

📎 Retrieved 3 chunks:
   [1] Page 1 | Relevance score: 0.87
   [2] Page 2 | Relevance score: 0.81
   [3] Page 4 | Relevance score: 0.74

   Show chunk text? (y/n): n

⏳ Generating answer...
============================================================
✅ Answer:
The document discusses retrieval augmented generation and how it
can be used to build AI systems grounded in real documents.
============================================================
```

---

## 🐛 Common Errors & Fixes

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `CUDA out of memory` | Add `os.environ['CUDA_VISIBLE_DEVICES'] = ''` at top of main.py |
| PDF gives empty text | PDF is a scanned image — install `pytesseract` for OCR |
| Answer is wrong/irrelevant | Try `--chunk-size 800` or `--chunk-size 1000` |
| `Collection already exists` | The script auto-deletes old collections — if it fails, restart Python |

---

## 🔬 Experiment Ideas (for class)

1. Try different `--chunk-size` values: 300, 500, 1000
2. Ask the same question each time — which chunk size gives the best answer?
3. Ask a question where the answer spans two pages — does RAG handle it?
4. Ask something NOT in the document — does it correctly say "I don't know"?

---

## 🧠 What Each Part Does

| Code Section | What it does |
|---|---|
| `load_pdf()` | Opens PDF with PyMuPDF, reads text page by page |
| `make_chunks()` | Splits text into overlapping windows of fixed size |
| `build_vector_store()` | Encodes chunks with SentenceTransformers, stores in ChromaDB |
| `retrieve()` | Converts query to embedding, finds top-K nearest chunks |
| `generate_answer()` | Builds prompt = context + question, sends to Flan-T5 |
