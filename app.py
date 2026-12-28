import os
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="COAL AI Agent", page_icon="📘")
st.title("COAL Textbook AI Agent")

# API key from Streamlit Secrets
if "GOOGLE_API_KEY" in st.secrets:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]

api_key = os.environ.get("GOOGLE_API_KEY", "")

@st.cache_resource
def build_vector_store(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)
    embeddings = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004",
    google_api_key=api_key
)

    return FAISS.from_texts(chunks, embedding=embeddings)

def answer_question(vector_store, question):
    docs = vector_store.similarity_search(question, k=4)
    context = "\n\n".join([d.page_content for d in docs])
    prompt = f"""You are a strict Computer Organization & Assembly Language (COAL) textbook assistant.
Answer the user's question ONLY using the provided context from the COAL textbook.
If the answer is not found in the context, or the question is unrelated to the textbook, reply with strictly: None

Context:
{context}

Question: {question}
Answer:"""
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
    response = llm.invoke(prompt)
    return response.content.strip()

vector_store = None
default_pdf = "coal_book.pdf"

if os.path.exists(default_pdf) and api_key:
    with st.spinner("Loading COAL textbook..."):
        vector_store = build_vector_store(default_pdf)
else:
    uploaded_pdf = st.sidebar.file_uploader("Upload COAL Textbook PDF", type="pdf")
    if uploaded_pdf and api_key:
        with open("temp_book.pdf", "wb") as f:
            f.write(uploaded_pdf.read())
        with st.spinner("Processing PDF..."):
            vector_store = build_vector_store("temp_book.pdf")

if not api_key:
    st.error("GOOGLE_API_KEY is missing in Streamlit Secrets.")
elif vector_store is None:
    st.info("Please upload the COAL textbook PDF from the sidebar.")
else:
    question = st.text_input("Ask a question from the COAL textbook:")
    if question:
        with st.spinner("Searching textbook..."):
            ans = answer_question(vector_store, question)
        st.markdown("### Answer:")
        st.write(ans)
