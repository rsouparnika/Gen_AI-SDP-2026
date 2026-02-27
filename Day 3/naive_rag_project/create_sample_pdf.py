"""
Creates a sample PDF about AI/ML for students to test the RAG system.
Run: python create_sample_pdf.py
"""
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.units import cm

content = [
    ("Introduction to Artificial Intelligence", None),
    (None, """Artificial Intelligence (AI) is the simulation of human intelligence in machines that are programmed 
to think and learn. AI systems are designed to perform tasks that typically require human intelligence, 
such as understanding language, recognizing patterns, solving problems, and making decisions. 
The field of AI has grown rapidly in recent decades and is now used in almost every industry."""),

    ("What is Machine Learning?", None),
    (None, """Machine Learning (ML) is a subset of Artificial Intelligence where systems learn from data 
without being explicitly programmed. Instead of writing rules manually, we train models on large 
datasets and the model learns the patterns by itself. There are three main types of machine learning: 
supervised learning, unsupervised learning, and reinforcement learning. 
In supervised learning, the model learns from labeled examples. In unsupervised learning, 
the model finds hidden patterns in data without labels. In reinforcement learning, 
an agent learns by interacting with an environment and receiving rewards or penalties."""),

    ("Deep Learning and Neural Networks", None),
    (None, """Deep Learning is a specialized form of Machine Learning that uses neural networks with many layers. 
These networks are called deep because they have many hidden layers between the input and output. 
Deep learning has revolutionized fields like computer vision, speech recognition, and natural language processing. 
Famous deep learning architectures include Convolutional Neural Networks (CNNs) for image tasks, 
Recurrent Neural Networks (RNNs) for sequential data, and Transformers for language tasks. 
The Transformer architecture, introduced in the paper 'Attention is All You Need' in 2017, 
became the foundation for modern large language models like GPT and BERT."""),

    ("Large Language Models (LLMs)", None),
    (None, """Large Language Models are AI systems trained on massive amounts of text data to understand and 
generate human language. They are built using the Transformer architecture and are trained using 
self-supervised learning on billions of words from the internet, books, and other sources. 
Famous LLMs include GPT-4 by OpenAI, Claude by Anthropic, Gemini by Google, and LLaMA by Meta. 
LLMs can perform many tasks including question answering, summarization, translation, code generation, 
and creative writing. However, they have a significant limitation: they can only use knowledge from 
their training data and cannot access real-time or private information."""),

    ("What is RAG — Retrieval Augmented Generation?", None),
    (None, """Retrieval Augmented Generation, or RAG, is a technique that combines information retrieval with 
language generation to improve the accuracy and relevance of AI responses. In a RAG system, 
when a user asks a question, the system first searches a knowledge base of documents to find 
relevant information, then passes that information along with the question to a language model 
to generate an accurate answer. RAG was introduced by researchers at Facebook AI in 2020. 
It solves two major problems with large language models: hallucination and lack of access to 
private or recent data. By grounding the model's response in retrieved documents, 
RAG systems are much more factually accurate than standard LLMs."""),

    ("How RAG Works — Step by Step", None),
    (None, """A RAG pipeline consists of two main phases: indexing and retrieval. 
During indexing, documents are loaded, split into smaller chunks (typically 300 to 1000 characters), 
converted into numerical vectors called embeddings using an embedding model, 
and stored in a vector database. During retrieval, when a user asks a question, 
the question is also converted to an embedding vector. The system then searches the vector database 
for chunks whose embeddings are most similar to the question embedding. 
The most relevant chunks are retrieved and combined with the original question into a prompt, 
which is sent to the language model to generate a final answer. 
The language model uses only the retrieved context to form its answer."""),

    ("Vector Databases and Embeddings", None),
    (None, """An embedding is a dense numerical representation of text that captures its semantic meaning. 
Two pieces of text with similar meanings will have embeddings that are mathematically close to each other, 
even if they use different words. For example, 'heart attack' and 'cardiac arrest' will have 
very similar embeddings because they mean the same thing. Embeddings are created using 
specialized models called embedding models, such as sentence-transformers from Hugging Face. 
A vector database is a specialized database designed to store and search these embedding vectors efficiently. 
Popular vector databases include ChromaDB, Pinecone, Weaviate, Qdrant, and FAISS. 
ChromaDB is especially popular for local development because it runs entirely in memory 
with no external services required."""),

    ("Chunking Strategies in RAG", None),
    (None, """Chunking is the process of splitting a large document into smaller pieces before storing them in 
a vector database. The choice of chunk size significantly affects RAG performance. 
If chunks are too small (for example, 100 characters), each chunk may not contain enough context, 
leading to incomplete or incorrect answers. If chunks are too large (for example, 2000 characters), 
the retrieved chunk contains too much irrelevant information, making it harder for the language model 
to find the right answer. A chunk size of 500 to 800 characters with an overlap of 100 to 150 characters 
is a good starting point for most use cases. Overlap means that adjacent chunks share some text, 
which prevents important information from being cut off at chunk boundaries."""),

    ("Applications of RAG", None),
    (None, """RAG has many practical applications across industries. In customer support, companies build 
chatbots that can answer questions by reading from product manuals, FAQs, and support documents. 
In healthcare, RAG systems help doctors find relevant information from medical literature and patient records. 
In legal, lawyers use RAG to search through case law, contracts, and regulations. 
In education, universities build RAG-powered tutoring systems that answer student questions 
based on course materials and textbooks. In enterprise, companies build internal knowledge bases 
where employees can ask questions about company policies, procedures, and documentation. 
The key advantage of RAG is that it can work with any private document without needing to 
retrain the underlying language model, which would be very expensive and time-consuming."""),
]

doc = SimpleDocTemplate(
    "naive_rag_project/sample_document.pdf",
    pagesize=A4,
    rightMargin=2*cm, leftMargin=2*cm,
    topMargin=2*cm, bottomMargin=2*cm
)

styles = getSampleStyleSheet()
story = []

for heading, body in content:
    if heading:
        p = Paragraph(f"<b>{heading}</b>", styles["Heading2"])
        story.append(p)
        story.append(Spacer(1, 0.3*cm))
    if body:
        p = Paragraph(body.replace("\n", " "), styles["BodyText"])
        story.append(p)
        story.append(Spacer(1, 0.5*cm))

doc.build(story)
print("✅ Sample PDF created: naive_rag_project/sample_document.pdf")
print("   Now run: python naive_rag_project/main.py --pdf naive_rag_project/sample_document.pdf")
