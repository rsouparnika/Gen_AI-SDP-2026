# 🔀 Mini Project 3 — Hybrid Search + Citations

Combine **keyword search (BM25)** + **vector search** for better results.
Show exactly **which page** each answer came from.

---

## 📁 Folder Structure

```
hybrid_search/
├── hybrid.py              ← main script
├── requirements.txt       ← dependencies
├── README.md              ← this file
└── sample_document.pdf    ← COPY FROM PROJECT 1
```

> ⚠️ Copy `sample_document.pdf` from Project 1 into this folder!

---

## ⚙️ Install (one new library needed)

```powershell
pip install scikit-learn numpy
```
(Other libraries already installed from Projects 1 & 2)

---

## ▶️ How to Run

```powershell
# Default hybrid (50% BM25 + 50% vector)
python hybrid.py --pdf sample_document.pdf

# Pure vector search only
python hybrid.py --pdf sample_document.pdf --alpha 0.0

# Pure keyword search only
python hybrid.py --pdf sample_document.pdf --alpha 1.0

# More weight on keywords
python hybrid.py --pdf sample_document.pdf --alpha 0.7
```

---

## 💬 Example Output

```
=================================================================
❓ Question: What are vector databases used for?
=================================================================

📎 Retrieved Chunks (with scores):
   #    Page     Hybrid     BM25   Vector
   ---- ------   --------   -----  ------
   1    2        0.821      0.754  0.889
   2    1        0.743      0.612  0.874
   3    2        0.651      0.590  0.712

✅ Answer:
   Vector databases store and search embedding vectors efficiently.
   Popular examples include ChromaDB, Pinecone, and FAISS.

📚 Citations (sources used):
   [1] Page 2 — "A vector database is a specialized database designed
                  to store and search these embedding vectors..."
   [2] Page 1 — "An embedding is a dense numerical representation..."
   [3] Page 2 — "Popular vector databases include ChromaDB, Pinecone..."
=================================================================
```

---

## 🧠 Key Concept — How Hybrid Search Works

```
Query: "cardiac arrest treatment"

BM25 Score    → finds chunks with EXACT words "cardiac", "arrest"
Vector Score  → finds chunks with MEANING of "heart attack treatment"

Hybrid Score  = 0.5 × BM25 + 0.5 × Vector
             → gets the BEST of both worlds!
```

---

## 🔬 Experiment Ideas

| Try this | Command |
|----------|---------|
| Pure vector | `--alpha 0.0` |
| Pure keyword | `--alpha 1.0` |
| Favor keywords | `--alpha 0.7` |
| Favor meaning | `--alpha 0.3` |

Ask the same question with each alpha value.
Which gives better answers? Write your observation!

---

## 📊 Observation Worksheet

| Alpha | BM25 Weight | Vector Weight | Answer Quality |
|-------|------------|---------------|----------------|
| 0.0   | 0%         | 100%          |                |
| 0.3   | 30%        | 70%           |                |
| 0.5   | 50%        | 50%           |                |
| 0.7   | 70%        | 30%           |                |
| 1.0   | 100%       | 0%            |                |

**Best alpha for my document:** ________
**Reason:** ________
