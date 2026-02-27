"""
=============================================================
  Mini Project 3 — Hybrid Search + Citations
  Goal: Combine keyword search + vector search
        and show WHERE the answer came from (citation)
=============================================================
  Run:
    python hybrid.py --pdf sample_document.pdf
=============================================================
"""

import argparse
import fitz  # PyMuPDF
import chromadb
import math
from collections import Counter
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from transformers import pipeline

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL   = "google/flan-t5-small"
CHUNK_SIZE  = 500
OVERLAP     = 100
TOP_K       = 3
ALPHA       = 0.5   # 0.5 = equal weight to BM25 and vector

# ── Step 1: Load PDF ──────────────────────────────────────
def load_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append({"text": text, "page": page_num + 1})
    return pages

# ── Step 2: Chunk text ────────────────────────────────────
def make_chunks(pages, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    for page_data in pages:
        text     = page_data["text"]
        page_num = page_data["page"]
        start    = 0
        while start < len(text):
            end        = start + chunk_size
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append({
                    "text":     chunk_text,
                    "page":     page_num,
                    "chunk_id": len(chunks)
                })
            start += chunk_size - overlap
    return chunks

# ══════════════════════════════════════════════════════════
#  BM25 — Keyword Search (simplified)
#  BM25 = Best Match 25, a classic keyword ranking formula
#  It counts how many query words appear in each chunk
#  and gives higher score to chunks where rare words appear
# ══════════════════════════════════════════════════════════

def tokenize(text):
    """Simple tokenizer — lowercase and split by spaces/punctuation"""
    import re
    return re.findall(r'\b\w+\b', text.lower())

def build_bm25_index(chunks):
    """
    Pre-compute word frequencies for BM25 scoring.
    Returns: (chunk_word_counts, doc_freqs, avg_chunk_len)
    """
    chunk_tokens   = [tokenize(c["text"]) for c in chunks]
    chunk_lengths  = [len(t) for t in chunk_tokens]
    avg_len        = sum(chunk_lengths) / len(chunk_lengths)
    N              = len(chunks)

    # Document frequency: how many chunks contain each word
    doc_freqs = Counter()
    for tokens in chunk_tokens:
        for word in set(tokens):
            doc_freqs[word] += 1

    return chunk_tokens, doc_freqs, avg_len, N

def bm25_score(query_tokens, chunk_tokens, doc_freqs, avg_len, N, k1=1.5, b=0.75):
    """
    BM25 score for one chunk.
    Higher = more relevant to query keywords.
    k1 and b are standard BM25 tuning parameters.
    """
    score      = 0.0
    chunk_len  = len(chunk_tokens)
    chunk_freq = Counter(chunk_tokens)

    for word in query_tokens:
        if word not in chunk_freq:
            continue
        tf  = chunk_freq[word]
        idf = math.log((N - doc_freqs[word] + 0.5) / (doc_freqs[word] + 0.5) + 1)
        tf_norm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * chunk_len / avg_len))
        score  += idf * tf_norm

    return score

# ══════════════════════════════════════════════════════════
#  Vector Search using ChromaDB + SentenceTransformers
# ══════════════════════════════════════════════════════════

def build_vector_index(chunks, model):
    client = chromadb.Client()
    try:
        client.delete_collection("hybrid_docs")
    except Exception:
        pass
    collection = client.create_collection("hybrid_docs")
    texts      = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False)
    collection.add(
        documents  = texts,
        embeddings = embeddings.tolist(),
        ids        = [str(c["chunk_id"]) for c in chunks],
        metadatas  = [{"page": c["page"], "chunk_id": c["chunk_id"]} for c in chunks]
    )
    # Also keep embeddings for cosine similarity
    return collection, embeddings

# ══════════════════════════════════════════════════════════
#  HYBRID SEARCH — combine BM25 + Vector scores
# ══════════════════════════════════════════════════════════

def hybrid_search(query, chunks, model, chunk_tokens, doc_freqs,
                  avg_len, N, all_embeddings, alpha=ALPHA, top_k=TOP_K):
    """
    Final score = alpha * BM25_score + (1 - alpha) * vector_score

    alpha = 0.5  →  equal weight (recommended starting point)
    alpha = 1.0  →  pure keyword search
    alpha = 0.0  →  pure vector search
    """
    query_tokens   = tokenize(query)
    query_embedding = model.encode([query])

    # Compute vector similarity scores for all chunks
    vector_scores = cosine_similarity(query_embedding, all_embeddings)[0]

    # Normalize vector scores to 0-1
    v_min, v_max = vector_scores.min(), vector_scores.max()
    if v_max > v_min:
        vector_scores = (vector_scores - v_min) / (v_max - v_min)

    # Compute BM25 scores for all chunks
    bm25_scores = np.array([
        bm25_score(query_tokens, chunk_tokens[i], doc_freqs, avg_len, N)
        for i in range(len(chunks))
    ])

    # Normalize BM25 scores to 0-1
    b_min, b_max = bm25_scores.min(), bm25_scores.max()
    if b_max > b_min:
        bm25_scores = (bm25_scores - b_min) / (b_max - b_min)

    # Combine: hybrid = alpha * BM25 + (1 - alpha) * vector
    hybrid_scores = alpha * bm25_scores + (1 - alpha) * vector_scores

    # Get top-K indices
    top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append({
            "chunk":        chunks[idx],
            "hybrid_score": round(float(hybrid_scores[idx]), 3),
            "bm25_score":   round(float(bm25_scores[idx]), 3),
            "vector_score": round(float(vector_scores[idx]), 3),
        })
    return results

# ── Generate answer ───────────────────────────────────────
def generate_answer(query, retrieved_chunks, llm):
    context = "\n---\n".join([r["chunk"]["text"] for r in retrieved_chunks])
    prompt  = (
        f"Answer based ONLY on the context below. "
        f"If not in context, say 'Not found in document.'\n\n"
        f"Context:\n{context[:1800]}\n\n"
        f"Question: {query}\nAnswer:"
    )
    out = llm(prompt, max_new_tokens=150, do_sample=False)
    return out[0]["generated_text"]

# ── Print results with citations ──────────────────────────
def print_results_with_citations(query, retrieved, answer):
    print("\n" + "=" * 65)
    print(f"❓ Question: {query}")
    print("=" * 65)

    print(f"\n📎 Retrieved Chunks (with scores):")
    print(f"   {'#':<4} {'Page':<6} {'Hybrid':>8} {'BM25':>8} {'Vector':>8}")
    print(f"   {'-'*4} {'-'*6} {'-'*8} {'-'*8} {'-'*8}")
    for i, r in enumerate(retrieved):
        page   = r["chunk"]["page"]
        h      = r["hybrid_score"]
        b      = r["bm25_score"]
        v      = r["vector_score"]
        print(f"   {i+1:<4} {page:<6} {h:>8.3f} {b:>8.3f} {v:>8.3f}")

    print(f"\n✅ Answer:")
    print(f"   {answer}")

    print(f"\n📚 Citations (sources used):")
    for i, r in enumerate(retrieved):
        chunk_preview = r["chunk"]["text"][:80].replace("\n", " ")
        print(f"   [{i+1}] Page {r['chunk']['page']} — \"{chunk_preview}...\"")

    print("=" * 65)

# ── Compare Naive vs Hybrid ───────────────────────────────
def compare_naive_vs_hybrid(query, naive_chunks, hybrid_chunks, model, llm):
    print("\n" + "🔄 " * 20)
    print("  NAIVE vs HYBRID COMPARISON")
    print("🔄 " * 20)

    # Naive: pure vector only
    q_emb          = model.encode([query])
    naive_embeddings = model.encode([c["text"] for c in naive_chunks])
    naive_scores   = cosine_similarity(q_emb, naive_embeddings)[0]
    top_naive      = np.argsort(naive_scores)[::-1][:TOP_K]
    naive_retrieved = [{"chunk": naive_chunks[i], "score": naive_scores[i]} for i in top_naive]

    naive_context  = "\n---\n".join([r["chunk"]["text"] for r in naive_retrieved])
    naive_prompt   = f"Answer based on context:\n{naive_context[:1800]}\n\nQ: {query}\nAnswer:"
    naive_answer   = llm(naive_prompt, max_new_tokens=150, do_sample=False)[0]["generated_text"]

    hybrid_answer  = generate_answer(query, hybrid_chunks, llm)

    print(f"\n❓ Question: {query}\n")
    print(f"  🔵 NAIVE (vector only):")
    print(f"     Pages used: {[r['chunk']['page'] for r in naive_retrieved]}")
    print(f"     Answer: {naive_answer[:200]}")

    print(f"\n  🟢 HYBRID (BM25 + vector):")
    print(f"     Pages used: {[r['chunk']['page'] for r in hybrid_chunks]}")
    print(f"     Answer: {generate_answer(query, hybrid_chunks, llm)[:200]}")
    print()

# ── Main ──────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf",   required=True)
    parser.add_argument("--alpha", type=float, default=ALPHA,
                        help="0=pure vector, 1=pure keyword, 0.5=hybrid (default)")
    args = parser.parse_args()

    print("=" * 65)
    print("  🔀 Mini Project 3 — Hybrid Search + Citations")
    print("=" * 65)

    print(f"\n📄 Loading PDF...")
    pages  = load_pdf(args.pdf)
    chunks = make_chunks(pages)
    print(f"   ✅ {len(pages)} pages | {len(chunks)} chunks")

    print(f"\n🔢 Building vector index...")
    model                        = SentenceTransformer(EMBED_MODEL)
    collection, all_embeddings   = build_vector_index(chunks, model)
    print(f"   ✅ Vector index ready")

    print(f"\n📝 Building BM25 keyword index...")
    chunk_tokens, doc_freqs, avg_len, N = build_bm25_index(chunks)
    print(f"   ✅ BM25 index ready")

    print(f"\n🤖 Loading LLM...")
    llm = pipeline("text-generation", model=LLM_MODEL)
    print(f"   ✅ LLM ready")

    print(f"\n⚙️  Alpha = {args.alpha}  (BM25 weight={args.alpha}, Vector weight={1-args.alpha})")
    print(f"   Tip: run with --alpha 0.0 for pure vector, --alpha 1.0 for pure keyword\n")

    # Demo comparison on one question
    demo_q = "What is a vector database?"
    print(f"🎯 Running demo comparison on: '{demo_q}'")
    hybrid_results = hybrid_search(
        demo_q, chunks, model, chunk_tokens, doc_freqs,
        avg_len, N, all_embeddings, alpha=args.alpha
    )
    compare_naive_vs_hybrid(demo_q, chunks, hybrid_results, model, llm)

    # Interactive Q&A
    print("\n💬 Now ask your own questions! Type 'quit' to exit.")
    print(f"   (Showing scores: Hybrid | BM25 | Vector for each retrieved chunk)\n")

    while True:
        query = input("❓ Your question: ").strip()
        if not query or query.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break

        results = hybrid_search(
            query, chunks, model, chunk_tokens, doc_freqs,
            avg_len, N, all_embeddings, alpha=args.alpha
        )
        answer = generate_answer(query, results, llm)
        print_results_with_citations(query, results, answer)

if __name__ == "__main__":
    main()
