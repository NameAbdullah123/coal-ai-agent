import os
import time
import tempfile
import streamlit as st
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Page setup
st.set_page_config(page_title="COAL Textbook AI Agent", page_icon="📚")
st.title("COAL Textbook AI Agent")

# Check API key in Streamlit Secrets
api_key = st.secrets.get("GOOGLE_API_KEY")
if not api_key:
    st.error("GOOGLE_API_KEY is missing in Streamlit Secrets.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key


@st.cache_resource(show_spinner=False)
def build_vector_store(file_bytes: bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        status_text = st.empty()
        progress_bar = st.progress(0)

        # Read PDF page-by-page with live progress
        status_text.text("Opening PDF...")
        reader = PdfReader(tmp_path)
        total_pages = len(reader.pages)
        docs = []

        for idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(page_content=text, metadata={"page": idx + 1}))
            if (idx + 1) % 5 == 0 or (idx + 1) == total_pages:
                progress_bar.progress((idx + 1) / total_pages)
                status_text.text(f"Reading pages: {idx + 1} / {total_pages}")

        # Split text into chunks
        status_text.text("Splitting text into chunks...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks = splitter.split_documents(docs)
        total_chunks = len(chunks)

        # Updated embedding model to fix 404 NOT_FOUND error
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=api_key,
        )

        # Process chunks in batches so it doesn't hit rate limits
        batch_size = 50
        vector_store = None

        for i in range(0, total_chunks, batch_size):
            batch = chunks[i : i + batch_size]
            if vector_store is None:
                vector_store = FAISS.from_documents(batch, embeddings)
            else:
                vector_store.add_documents(batch)

            done = min(i + batch_size, total_chunks)
            progress = done / total_chunks
            progress_bar.progress(progress)
            status_text.text(
                f"Processing chunks: {done} / {total_chunks} ({int(progress * 100)}%)"
            )
            time.sleep(0.5)

        status_text.empty()
        progress_bar.empty()
        return vector_store
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# Sidebar PDF upload
with st.sidebar:
    st.header("Upload COAL Textbook PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

if not uploaded_file:
    st.info("Please upload the COAL textbook PDF from the sidebar.")
    st.stop()

vector_store = build_vector_store(uploaded_file.getvalue())
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

# Gemini LLM (updated model)
llm = ChatGoogleGenerativeAI(
    model="models/gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0.3,
)

prompt_template = ChatPromptTemplate.from_template(
    """You are a helpful Computer Organization and Assembly Language (COAL) tutor.
Answer the student's question clearly using the provided textbook context.
If the answer is not in the context, say you couldn't find it in the uploaded PDF.

Context:
{context}

Question: {question}
Answer:"""
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt_template
    | llm
    | StrOutputParser()
)

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if question := st.chat_input("Ask a question from your COAL textbook..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = rag_chain.invoke(question)
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )
            except Exception as e:
                st.error(f"Error: {e}")
