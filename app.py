


import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_together import Together

# Load environment variables
load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")

PDF_DIR = "pdfs"
os.makedirs(PDF_DIR, exist_ok=True)

# Initialize LLM
llm = Together(
    model="mistralai/Mixtral-8x7B-Instruct-v0.1",
    temperature=0.7,
    max_tokens=512,
)

# Prompt template
prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant. Use the following context to answer the question:

<context>
{context}
</context>

Question: {question}
""")

# Embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)
# UI
st.title("📄 Chat with your PDFs")
uploaded_files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)
query = st.text_input("Ask a question about the PDF(s)")

if uploaded_files:
    all_docs = []
    for uploaded_file in uploaded_files:
        pdf_path = os.path.join(PDF_DIR, uploaded_file.name)
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.read())
        loader = PDFPlumberLoader(pdf_path)
        all_docs.extend(loader.load())

    # Split documents
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(all_docs)

    # Persist or reload vectorstore
    db = FAISS.from_documents(chunks, embedding_model)
    retriever = db.as_retriever()

    if query:
        # Get relevant context
        relevant_docs = retriever.get_relevant_documents(query)
        context_text = "\n\n".join([doc.page_content for doc in relevant_docs])

        # LLM chain
        chain = prompt | llm
        response = chain.invoke({
            "context": context_text,
            "question": query,
        })

        # Display
        st.markdown("### 💬 Answer:")
        st.write(response)
