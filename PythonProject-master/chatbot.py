import streamlit as st
import os
import requests
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Streamlit page setup
st.set_page_config(page_title="PDF Chatbot (Gemini REST)", layout="wide")
st.header("📄 My PDF Chatbot ")

# Sidebar for uploading files
with st.sidebar:
    st.title("📁 Upload Your Document")
    uploaded_file = st.file_uploader("Upload a PDF file and ask questions:", type="pdf")

# REST call to Gemini
def ask_gemini(prompt, api_key):

    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent"
    headers = {"Content-Type": "application/json"}
    data = {"contents": [{"parts": [{"text": prompt}]}]}
    response = requests.post(f"{url}?key={api_key}", headers=headers, json=data)
    result = response.json()
    return result["candidates"][0]["content"]["parts"][0]["text"]

# Process uploaded PDF
if uploaded_file is not None:
    pdf_reader = PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text

    if not text.strip():
        st.warning("❗ No extractable text found in the PDF.")
    else:
        # Split text into manageable chunks
        text_splitter = RecursiveCharacterTextSplitter(
            separators=["\n", "\n\n", ".", " "],
            chunk_size=1000,
            chunk_overlap=150,
            length_function=len,
        )
        chunks = text_splitter.split_text(text)

        # Create embeddings using Hugging Face model
        embeddings = HuggingFaceEmbeddings(model_name="all-mpnet-base-v2")
        vector_store = FAISS.from_texts(chunks, embeddings)

        st.success("✅ PDF processed and embedded into vector store!")

        # Ask a question
        user_question = st.text_input("🤖 Ask a question about the PDF:")

        if user_question:
            if not GOOGLE_API_KEY:
                st.error("🚫 GOOGLE_API_KEY not found. Please set it in `.env`.")
            else:
                # Find relevant documents
                docs = vector_store.similarity_search(user_question)
                combined_docs = " ".join([doc.page_content for doc in docs])

                # Build the Gemini prompt
                prompt = (
                    f"Here is the relevant information from the PDF:\n\n{combined_docs}\n\n"
                    f"Based on this, answer the user's question: {user_question}"
                )
                answer = ask_gemini(prompt, GOOGLE_API_KEY)

                st.subheader("💬 Answer from Gemini (REST):")
                st.write(answer)
