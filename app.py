import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AnswerX - Local AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.markdown("""
    <style>
        .block-container { padding-top: 2rem; }
        .stChatMessage { border-radius: 12px; }
    </style>
""", unsafe_allow_html=True)

st.title("🤖 Local AI Chatbot")
st.caption("Powered by Ollama + LangChain — running 100% locally")


# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    model_name = st.selectbox("Ollama Model", ["phi3.5", "llama3", "mistral", "gemma"])
    st.divider()
    if st.button("🗑️ Clear chat history"):
        st.session_state.messages = []
        st.session_state.history = []
        st.rerun()
    st.divider()
    st.markdown("**How to use:**")
    st.markdown("1. Add PDFs to `./context/`")
    st.markdown("2. Ask questions about them")
    st.markdown("3. The bot answers from your docs")

# ─── Load vectorstore (cached so it only runs once) ─────────────────────────
@st.cache_resource(show_spinner="Loading documents and building index...")
def load_vectorstore():
    directory = './context/'

    # Safety check
    if not os.path.exists(directory):
        os.makedirs(directory)
        return None, 0

    all_documents = []
    loaded_files = []

    for filename in os.listdir(directory):
        if filename.endswith('.pdf'):
            try:
                loader = PyPDFLoader(os.path.join(directory, filename))
                documents = loader.load()
                all_documents.extend(documents)
                loaded_files.append(filename)
            except Exception as e:
                st.warning(f"Could not load {filename}: {e}")

    if not all_documents:
        return None, 0

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    texts = text_splitter.split_documents(all_documents)

    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    if os.path.exists('chroma_db'):
        vectorstore = Chroma(embedding_function=embeddings, persist_directory="chroma_db")
    else:
        vectorstore = Chroma.from_documents(texts, embeddings, persist_directory="chroma_db")

    return vectorstore, len(loaded_files)

vectorstore, num_files = load_vectorstore()

# ─── Show status ────────────────────────────────────────────────────────────
if vectorstore is None:
    st.warning("⚠️ No PDFs found in `./context/`. Add some PDFs and restart the app.")
    st.stop()
else:
    st.success(f"✅ Loaded {num_files} PDF(s) from context directory.")

# ─── LLM & prompt ───────────────────────────────────────────────────────────
@st.cache_resource
def load_llm(model):
    return Ollama(model=model)

llm = load_llm(model_name)

system_prompt = """You are a helpful assistant that answers questions based on the provided context.
If the answer is not found in the context, clearly say you don't know rather than making something up.
Be concise and accurate.

Context from documents:
{context}

Chat history:
{history}"""

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{question}"),
])

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ─── Session state ───────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    st.session_state.history = []

# ─── Display chat history ────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ─── Chat input ──────────────────────────────────────────────────────────────
if query := st.chat_input("Ask something about your documents..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                relevant_docs = retriever.invoke(query)
                context_str = "\n\n".join(doc.page_content for doc in relevant_docs)

                llm_chain = qa_prompt | llm
                result = llm_chain.invoke({
                    "question": query,
                    "context": context_str,
                    "history": st.session_state.history
                })

                st.markdown(result)

                # Show sources in expander
                with st.expander("📄 Source documents"):
                    for i, doc in enumerate(relevant_docs):
                        source = doc.metadata.get("source", "Unknown")
                        page = doc.metadata.get("page", "?")
                        st.markdown(f"**Source {i+1}:** `{os.path.basename(source)}` — page {page}")
                        st.caption(doc.page_content[:300] + "...")

            except Exception as e:
                result = f"❌ Error: {e}"
                st.error(result)

    # Save to history
    st.session_state.messages.append({"role": "assistant", "content": result})
    st.session_state.history.append(HumanMessage(content=query))
    st.session_state.history.append(AIMessage(content=result))