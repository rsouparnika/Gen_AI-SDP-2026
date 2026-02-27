import PyPDF2
import os
import re

# 1️⃣ PDF path
pdf_path = r"C:\Users\Souparnika R\OneDrive\Desktop\Day 3\project2\sample.pdf"

# 2️⃣ Extract text from PDF
def extract_text_from_pdf(pdf_path):
    pdf_text = ""
    with open(pdf_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                pdf_text += page_text + "\n"
    return pdf_text

text = extract_text_from_pdf(pdf_path)
print("Extracted text length:", len(text))

# 3️⃣ Split text into sentences using regex
def split_into_sentences(text):
    # Splits on ., !, or ? followed by space or line break
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

# 4️⃣ Chunk text (500 words per chunk)
def chunk_text(text, chunk_size=500):
    sentences = split_into_sentences(text)
    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        current_chunk.append(sentence)
        current_length += len(sentence.split())
        if current_length >= chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

chunks = chunk_text(text, chunk_size=500)
print(f"Total chunks created: {len(chunks)}")

# 5️⃣ Save chunks (optional)
output_dir = r"C:\Users\Souparnika R\OneDrive\Desktop\Day 3\project2\pdf_chunks"
os.makedirs(output_dir, exist_ok=True)

for i, chunk in enumerate(chunks):
    with open(os.path.join(output_dir, f"chunk_{i+1}.txt"), "w", encoding="utf-8") as f:
        f.write(chunk)

print("Chunks saved successfully!")

# 6️⃣ Simple Q&A
def answer_question(question, chunks):
    question_words = set(question.lower().split())
    best_chunk = ""
    best_overlap = 0

    for chunk in chunks:
        chunk_words = set(chunk.lower().split())
        overlap = len(question_words & chunk_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_chunk = chunk

    return best_chunk if best_chunk else "Sorry, I couldn't find an answer in the document."

# 7️⃣ Interactive loop
print("\n📄 You can now ask questions about the PDF! Type 'exit' to quit.\n")
while True:
    user_question = input("Your question: ")
    if user_question.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break
    answer = answer_question(user_question, chunks)
    print("\nAnswer (from PDF):\n", answer, "\n")