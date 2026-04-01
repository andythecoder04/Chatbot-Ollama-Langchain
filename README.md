# Chatbot-Ollama-Langchain

**What it is**
A chatbot that runs 100% locally on your machine — no internet, no OpenAI, no API costs. You own everything.

**How it works — 3 steps:**

1. **Load & index your PDFs** — Your documents in `./context/` get read, split into chunks, and stored in a local vector database (ChromaDB). This lets the bot search through them efficiently.

2. **Find relevant context** — When you ask a question, the app searches ChromaDB for the most relevant chunks from your PDFs using embeddings (a way of measuring text similarity).

3. **Generate an answer** — Those relevant chunks get passed to a local LLM running via Ollama (in your case `phi3.5`), which reads them and writes a response grounded in your documents.

**The tech stack:**
- **Ollama** — runs the AI model locally on your Mac
- **LangChain** — connects all the pieces together
- **ChromaDB** — stores and searches your document embeddings
- **SentenceTransformers** — converts text into embeddings for similarity search
- **Streamlit** — the web interface you chat through

**The key idea** is called **RAG (Retrieval Augmented Generation)** — instead of the AI guessing answers from its training data, it retrieves facts directly from *your* documents before answering. That's why it can answer questions about any PDF you give it.
