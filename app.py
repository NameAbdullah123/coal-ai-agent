import os
import time
import streamlit as st
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="COAL Textbook AI Agent", page_icon="📚")
st.title("COAL Textbook AI Agent")

api_key = st.secrets.get("GOOGLE_API_KEY")
if not api_key:
    st.error("GOOGLE_API_KEY is missing in Streamlit Secrets.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key

PDF_PATH = "coal_textbook.pdf"


@st.cache_resource(show_spinner=False)
def build_vector_store(pdf_path: str):
    if not os.path.exists(pdf_path):
        st.error(f"PDF file '{pdf_path}' not found in the repository.")
        st.stop()

    status_text = st.empty()
    progress_bar = st.progress(0)

    status_text.text("Opening PDF...")
    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    docs = []

    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(page_content=text, metadata={"page": idx + 1}))
        if (idx + 1) % 5 == 0 or (idx + 1) == total_pages:
            progress_bar.progress((idx + 1) / total_pages)
            status_text.text(f"Reading pages: {idx + 1} / {total_pages}")

    status_text.text("Splitting text into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(docs)
    total_chunks = len(chunks)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )

    batch_size = 20
    vector_store = None

    for i in range(0, total_chunks, batch_size):
        batch = chunks[i : i + batch_size]

        # Auto-retry agar rate limit (429) aa jaye
        for attempt in range(5):
            try:
                if vector_store is None:
                    vector_store = FAISS.from_documents(batch, embeddings)
                else:
                    vector_store.add_documents(batch)
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "quota" in str(e).lower():
                    wait_time = 20 * (attempt + 1)
                    status_text.text(f"Rate limit hit. Waiting {wait_time}s before retrying...")
                    time.sleep(wait_time)
                else:
                    raise e

        done = min(i + batch_size, total_chunks)
        progress = done / total_chunks
        progress_bar.progress(progress)
        status_text.text(
            f"Processing chunks: {done} / {total_chunks} ({int(progress * 100)}%)"
        )
        time.sleep(2.5)

    status_text.empty()
    progress_bar.empty()
    return vector_store


vector_store = build_vector_store(PDF_PATH)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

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

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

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
