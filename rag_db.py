from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# Sample plant disease knowledge
docs = [
    Document(page_content="Yellow leaves may indicate nitrogen deficiency."),
    Document(page_content="Brown spots on leaves may indicate fungal infection."),
    Document(page_content="Wilting plants may indicate root rot or lack of water."),
]

# Load embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create vector database
vectorstore = FAISS.from_documents(docs, embeddings)

# Create retriever
retriever = vectorstore.as_retriever()