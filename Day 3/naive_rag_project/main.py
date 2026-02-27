"""
=============================================================
  Mini Project 1 — Chat with a PDF (Naive RAG)
  No paid API. Runs 100% on CPU.
=============================================================
  Stack:
    - PyMuPDF        → extract text from PDF
    - SentenceTransformers → create embeddings
    - ChromaDB       → store & search embeddings
    - Flan-T5 (HuggingFace) → generate answers
=============================================================
  How to run:
    python main.py --pdf your_file.pdf
=============================================================
"""

import argparse
import fitz  # PyMuPDF
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# ── Settings ──────────────────────────────────────────────
CHUNK_SIZE    = 500   # characters per chunk
CHUNK_OVERLAP = 100   # overlapping characters between chunks
TOP_K         = 3     # how many chunks to retrieve
EMBED_MODEL   = "all-MiniLM-L6-v2"          # fast & good on CPU
LLM_MODEL     = "google/flan-t5-base"        # free, small, CPU-friendly
COLLECTION    = "naive_rag_docs"


# ── Step 1: Load PDF and extract text ─────────────────────
def load_pdf(pdf_path):
    print(f"\n📄 Loading PDF: {pdf_path}")
    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():  # skip empty pages
            pages.append({"text": text, "page": page_num + 1})
    print(f"   ✅ Loaded {len(pages)} pages with text")
    return pages


# ── Step 2: Split text into overlapping chunks ────────────
def make_chunks(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    print(f"\n✂️  Chunking text (size={chunk_size}, overlap={overlap})")
    chunks = []
    for page_data in pages:
        text = page_data["text"]
        page_num = page_data["page"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text,
                    "page": page_num,
                    "chunk_id": len(chunks)
                })
            start += chunk_size - overlap   # move forward with overlap
    print(f"   ✅ Created {len(chunks)} chunks")
    return chunks


# ── Step 3: Create embeddings and store in ChromaDB ───────
def build_vector_store(chunks):
    print(f"\n🔢 Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    print(f"   Creating embeddings for {len(chunks)} chunks...")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    print(f"\n💾 Storing in ChromaDB...")
    client = chromadb.Client()

    # Delete collection if it already exists (fresh start)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass

    collection = client.create_collection(COLLECTION)
    collection.add(
        documents=texts,
        embeddings=embeddings.tolist(),
        ids=[str(c["chunk_id"]) for c in chunks],
        metadatas=[{"page": c["page"]} for c in chunks]
    )
    print(f"   ✅ Stored {len(chunks)} chunks in vector DB")
    return model, collection


# ── Step 4: Retrieve top-K relevant chunks ────────────────
def retrieve(query, model, collection, top_k=TOP_K):
    query_embedding = model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )
    chunks_retrieved = []
    for i in range(len(results["documents"][0])):
        chunks_retrieved.append({
            "text": results["documents"][0][i],
            "page": results["metadatas"][0][i]["page"],
            "distance": results["distances"][0][i]
        })
    return chunks_retrieved


# ── Step 5: Generate answer using LLM ────────────────────
def generate_answer(query, context_chunks, llm):
    context = "\n\n---\n\n".join([c["text"] for c in context_chunks])
    prompt = (
        f"Answer the question based ONLY on the context below. "
        f"If the answer is not in the context, say 'I don't know based on the provided document.'\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer:"
    )
    # Truncate prompt if too long for model
    prompt = prompt[:1800]
    result = llm(prompt, max_new_tokens=200, do_sample=False)
    return result[0]["generated_text"]


# ── Main: interactive Q&A loop ────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Chat with your PDF using Naive RAG")
    parser.add_argument("--pdf", required=True, help="Path to your PDF file")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap",    type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--top-k",      type=int, default=TOP_K)
    args = parser.parse_args()

    print("=" * 60)
    print("  🤖 Naive RAG — Chat with your PDF")
    print("=" * 60)

    # Build index
    pages      = load_pdf(args.pdf)
    chunks     = make_chunks(pages, args.chunk_size, args.overlap)
    model, col = build_vector_store(chunks)

    print(f"\n🤖 Loading LLM: {LLM_MODEL} (first time may take a minute...)")
    llm = pipeline("text2text-generation", model=LLM_MODEL)
    print("   ✅ LLM ready!")

    print("\n" + "=" * 60)
    print("  📚 Document indexed! You can now ask questions.")
    print("  Type 'quit' to exit | Type 'chunks' to see retrieved context")
    print("=" * 60)

    while True:
        print()
        query = input("❓ Your question: ").strip()

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break

        # Retrieve
        retrieved = retrieve(query, model, col, args.top_k)

        # Show sources
        print(f"\n📎 Retrieved {len(retrieved)} chunks:")
        for i, chunk in enumerate(retrieved):
            print(f"   [{i+1}] Page {chunk['page']} | Relevance score: {1 - chunk['distance']:.2f}")

        # Optionally show chunk text
        show = input("\n   Show chunk text? (y/n): ").strip().lower()
        if show == "y":
            for i, chunk in enumerate(retrieved):
                print(f"\n   --- Chunk {i+1} (Page {chunk['page']}) ---")
                print("  ", chunk["text"][:300], "...")

        # Generate answer
        print("\n⏳ Generating answer...")
        answer = generate_answer(query, retrieved, llm)
        print("\n" + "=" * 60)
        print(f"✅ Answer:\n{answer}")
        print("=" * 60)


if __name__ == "__main__":
    main()
