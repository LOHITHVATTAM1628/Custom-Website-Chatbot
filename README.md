# 🌐 Custom Website RAG Chatbot (LangChain + Gemini Embeddings + FAISS + Groq)

A **Retrieval-Augmented Generation (RAG)** chatbot built in Python that scrapes content from target website URLs, splits the text into overlapping chunks, converts them into vector embeddings using **Google Gemini**, indexes them in **FAISS**, and answers user questions with source citations powered by **Groq**.

---
<img width="2752" height="1536" alt="Gemini_Generated_Image_1di6ix1di6ix1di6" src="https://github.com/user-attachments/assets/bed7e6e2-9bd7-4e4a-9bf8-1e45d9632e65" />

## 📖 Table of Contents
1. [Core Concepts & Library Definitions](#-core-concepts--library-definitions)
2. [How RAG Works in This Project](#-how-rag-works-in-this-project)
3. [Step-by-Step Code Walkthrough](#-step-by-step-code-walkthrough)
4. [Installation & Setup](#-installation--setup)
5. [Troubleshooting & Future Improvements](#-troubleshooting--future-improvements)

---

## 🧠 Core Concepts & Library Definitions

### 1. What is RAG (Retrieval-Augmented Generation)?
**Definition:** An AI framework that connects a Large Language Model (LLM) to external knowledge sources (such as websites or PDFs). Instead of relying solely on pre-trained memory, the system **retrieves** relevant text snippets from your data and passes them into the LLM prompt so answers are grounded in facts and cite their sources.

### 2. Document Loaders (`WebBaseLoader` vs. `UnstructuredURLLoader`)
* **Definition:** Classes in `langchain_community.document_loaders` that fetch raw data from external sources (URLs, PDFs, CSVs) and convert them into standardized LangChain `Document` objects containing `page_content` (text) and `metadata` (source URL).
* **`WebBaseLoader` (Used in final code):** Uses `requests` and `BeautifulSoup` under the hood to download HTML and extract readable text. Supports passing custom HTTP headers (`header_template={"User-Agent": ...}`) so websites do not block requests with `403 Forbidden`.
* **`UnstructuredURLLoader` (Imported earlier):** Uses the `unstructured` library and `nltk` to partition HTML elements, but requires additional NLP data downloads (`punkt`, `averaged_perceptron_tagger`) and handles custom headers less reliably on protected sites.

### 3. Text Splitters (`langchain_text_splitters`)
* **Definition:** Utilities that divide long documents into smaller, semantically meaningful chunks so they fit within embedding model token limits and improve vector search precision.
* **`CharacterTextSplitter` (Used in your code):**
  * **How it works:** Splits text strictly at a single specified `separator` (such as `"\n"`) and merges pieces until they approach `chunk_size`.
  * **Key Parameters:**
    * `separator="\n"`: Tells the splitter to break text at newline characters.
    * `chunk_size=100`: Maximum number of characters per chunk.
    * `chunk_overlap=20`: Number of characters repeated between adjacent chunks so sentences cut at boundaries do not lose context.
* **`RecursiveCharacterTextSplitter` (Imported at top / Recommended upgrade):**
  * **How it works:** Tries splitting by a prioritized list of separators (`["\n\n", "\n", " ", ""]`)—first by paragraphs, then lines, then words—until every chunk fits inside `chunk_size`.
  * **Why it matters:** If a single paragraph has no `\n`, `CharacterTextSplitter` can exceed `chunk_size`, whereas `RecursiveCharacterTextSplitter` safely falls back to spaces without breaking words mid-way.

### 4. Vector Embeddings (`GoogleGenerativeAIEmbeddings`)
* **Definition:** A machine learning model that converts text strings into dense numerical arrays (vectors) where semantically similar meanings sit close together in mathematical space.
* **Usage in this project:** Uses Google's `gemini-embedding-001` model via `langchain_google_genai` to embed both the website chunks (during indexing) and the user's question (during querying).

### 5. Vector Store (`FAISS`)
* **Definition:** **Facebook AI Similarity Search** (`faiss-cpu`), an in-memory vector database library optimized for fast nearest-neighbor similarity search across dense vectors.
* **Usage in this project:** `FAISS.from_documents(text_chunk, embeddings)` stores every embedded chunk alongside its source URL metadata and retrieves the closest matching chunks when a user asks a question.

### 6. LLM Inference (`ChatGroq`)
* **Definition:** LangChain's integration with Groq's LPU (Language Processing Unit) inference API for ultra-fast open-weight LLM responses.
* **Usage in this project:** Runs `openai/gpt-oss-120b` with `temperature=0` (deterministic, factual output with minimal randomness) to synthesize answers strictly from retrieved website chunks.

### 7. QA Chain (`RetrievalQAWithSourcesChain` & `PromptTemplate`)
* **Definition:** A legacy chain from `langchain_classic.chains` that automates retrieving relevant documents from a vector store, stuffing them into a prompt (`chain_type="stuff"`), and returning both the final answer and the `SOURCES` metadata.
* **`PromptTemplate`:** Defines exact instructions for the LLM. By default, `RetrievalQAWithSourcesChain` includes a hardcoded legal contract example (`English law` / `28-pl`); supplying a custom `PromptTemplate` with `input_variables=["summaries", "question"]` overrides that behavior and forces strict grounding.

---

## 🔍 Step-by-Step Code Walkthrough

| Code Section | Purpose & What Happens Under the Hood |
| :--- | :--- |
| **1. Imports & NLTK Setup** | Imports core utilities (`os`, `sys`, `textwrap`) and LangChain modules. Downloads `punkt` and `averaged_perceptron_tagger` (only needed if using `UnstructuredURLLoader`; optional when using `WebBaseLoader`). |
| **2. API Key Configuration** | Sets `GROQ_API_KEY` (for LLM generation) and `GOOGLE_API_KEY` (for Gemini embeddings) in `os.environ`. |
| **3. Web Scraping (`WebBaseLoader`)** | Fetches HTML from the GeeksforGeeks LLM tutorial URLs using a browser-like `User-Agent` header and returns `data` (a list of `Document` objects). |
| **4. Text Chunking (`CharacterTextSplitter`)** | Splits `data` at `\n` into `text_chunk` pieces (`chunk_size=100`, `chunk_overlap=20`). Inspecting `text_chunk[0]` and `text_chunk[1]` verifies how text was segmented. |
| **5. Embedding & Indexing (`FAISS`)** | Tests `embeddings.embed_query("Hello World")` to confirm the Gemini API key works, then builds the searchable vector index with `FAISS.from_documents(text_chunk, embeddings)`. |
| **6. LLM Initialization (`ChatGroq`)** | Initializes `openai/gpt-oss-120b` at `temperature=0` and runs a standalone test query (`llm.invoke(...)`) before connecting it to RAG. |
| **7. Custom Prompt & Chain Setup** | Defines `PROMPT` with `{question}` and `{summaries}` (where LangChain injects retrieved chunks), sets fallback text (`"Bro Seriously!."`), and wires `llm` + `vectorstore.as_retriever()` into `RetrievalQAWithSourcesChain`. |
| **8. Interactive CLI Loop (`while True`)** | Continuously accepts user prompts via `input("Prompt: ")`, skips empty inputs, exits cleanly when `query == 'exit'`, and prints grounded answers with source URLs. |

---

## ⚙️ Installation & Setup

### 1. Install Required Packages
```bash
pip install -q --upgrade langchain langchain-community langchain-text-splitters langchain-classic
pip install -q --upgrade langchain-groq langchain-google-genai
pip install -q --upgrade beautifulsoup4 faiss-cpu
