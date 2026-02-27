# Nestlé HR Policy Chatbot — AI-Powered HR Assistant

A conversational chatbot that answers questions about the **Nestlé Human Resources Policy (2012)** using Retrieval-Augmented Generation (RAG). Built with LangChain, Anthropic Claude, sentence-transformers, ChromaDB, and Gradio.

---

## 1. Setting Up the Programming Environment

### Prerequisites

- Python 3.10 or later
- An [Anthropic API key](https://console.anthropic.com/) (free tier available)

### Install Required Packages

Open a terminal and run Cell 2 in the notebook, or install manually:

```bash
pip install langchain langchain-classic langchain-community langchain-anthropic \
            langchain-text-splitters langchain-huggingface chromadb \
            sentence-transformers pypdf gradio anthropic
```

| Package | Purpose |
|---|---|
| `langchain` | Core RAG orchestration framework |
| `langchain-classic` | Provides `RetrievalQA` chain |
| `langchain-community` | PDF loader, ChromaDB vector store |
| `langchain-anthropic` | Claude LLM integration |
| `langchain-huggingface` | HuggingFace embeddings (current API) |
| `langchain-text-splitters` | Chunking PDF text |
| `chromadb` | In-memory vector database |
| `sentence-transformers` | Free local embedding model (~80MB) |
| `pypdf` | Reading PDF files |
| `gradio` | Chat web interface |
| `anthropic` | Anthropic SDK (used internally by LangChain) |

### API Key Security

When you run the notebook, **Cell 3** prompts you securely:

```
Enter your Anthropic API key: ········
```

`getpass` hides your input and **never** writes the key to the `.ipynb` file. The key lives only in memory until the Jupyter kernel restarts.

> ⚠️ **Never** paste your API key directly into a notebook cell — it gets saved in the `.ipynb` JSON and can be accidentally committed to version control.

---

## 2. How PDF Documents Are Processed

### Step 1 — Load the PDF (Notebook Cell 5)

`PyPDFLoader` reads the local PDF and produces one `Document` object per page, preserving page-number metadata used later for source citation:

```
Nestlé HR Policy PDF (8 pages)
  └─► PyPDFLoader
        └─► 8 Document objects
              each: { page_content: "...", metadata: { "page": 0 } }
```

### Step 2 — Split into Overlapping Chunks (Notebook Cell 6)

Pages are split into smaller, overlapping chunks so that no sentence loses its context at a boundary:

```
RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
  └─► ~20 chunks  (each ≤ 1000 characters, overlapping by 200 characters)
```

**Why overlap?** If a key sentence falls at the edge of a 1000-character window, the 200-character overlap ensures it also appears fully in the next chunk — so the retrieval step will always find it.

---

## 3. How Text Vector Representations Are Created

### Step 3 — Generate Embeddings (Notebook Cell 7)

Each text chunk is converted into a high-dimensional numerical vector (an “embedding”) that captures its semantic meaning. Chunks that discuss similar topics produce similar vectors, enabling fast similarity search.

```
all-MiniLM-L6-v2  (sentence-transformers, free, ~80MB, runs on local CPU)
  └─► Each chunk  →  384-dimensional float vector
```

**Key properties of the embedding model:**
- **Free:** runs entirely on your CPU — no API key or cost required
- **First run:** downloads ~80MB of model weights (cached for all future runs)
- **384 dimensions:** compact but accurate for sentence-level semantic search

### Step 4 — Store in ChromaDB (Notebook Cell 7)

All chunk vectors are stored in an **in-memory ChromaDB** vector store. ChromaDB uses cosine similarity to quickly find the most relevant chunks for any query.

```
ChromaDB (in-memory vector store)
  └─► Stores: chunk text + 384-dim vector + page metadata
  └─► Retrieval: cosine similarity search returns top-k most relevant chunks
```

---

## 4. How the Question-Answering System Works

### Step 5 — Initialise Claude (Notebook Cell 8)

The Claude LLM is configured with two key settings:

```python
llm = ChatAnthropic(
    model="claude-3-haiku-20240307",
    temperature=0,         # deterministic, factual answers
    max_tokens=1024,
)
```

- **`claude-3-haiku`:** Anthropic’s fastest model — ideal for retrieval Q&A tasks
- **`temperature=0`:** Produces consistent, factual answers with no creative variation

### Step 6 — Prompt Engineering (Notebook Cell 9)

The prompt instructs Claude to:
1. **Answer only from the retrieved context** — prevents hallucination
2. **Give an honest fallback** when the answer is not in the policy
3. **Always respond in English**

```
You are a helpful Nestlé HR Policy Assistant.
Use ONLY the context below to answer the question.
If the answer cannot be found, respond:
  "I don’t have enough information from the Nestlé HR Policy to answer that question."

Context: {retrieved chunks}
Question: {user’s question}
Answer: ...
```

### Step 7 — RAG Pipeline (Notebook Cell 10)

When a user asks a question, the full pipeline runs automatically:

```
User Question
  │
  ├─► Embed with all-MiniLM-L6-v2
  │
  ├─► ChromaDB similarity search (k=3)
  │     └─► Returns 3 most relevant text chunks
  │
  ├─► LangChain RetrievalQA (“stuff” mode)
  │     └─► Concatenates chunks + question into prompt
  │
  └─► Claude (claude-3-haiku-20240307)
        └─► Generates answer
              └─► + Source page numbers appended
```

**“Stuff” mode** means all retrieved chunks are concatenated directly into the prompt context. This works well for a compact 8-page document where 3 chunks fit comfortably within Claude’s context window.

---

## 5. Using the Chatbot Interface

### Launch (Notebook Cell 11)

Run Cell 11 to start the Gradio interface. A local URL appears in the output:

```
Running on local URL: http://127.0.0.1:7860
```

Click the URL to open the chatbot in your browser.

### Interface Layout

```
┌───────────────────────────────────────────────────┐
│  🏢 Nestlé HR Policy Assistant                    │
│  Ask me anything about the Nestlé HR Policy (2012) │
├───────────────────────────────────────────────────┤
│  [Conversation history]                              │
│                                                     │
│  You:  What is Nestlé’s training policy?            │
│  Bot:  Learning is central to Nestlé’s culture...  │
│        📖 Source: Page 6                            │
├───────────────────────────────────────────────────┤
│  [Ask a question...              ] [Ask ▶]          │
│  [🗑️ Clear Conversation]                           │
└───────────────────────────────────────────────────┘
```

### How to Use

| Action | How |
|---|---|
| **Ask a question** | Type in the text box and press **Enter** or click **Ask ▶** |
| **See sources** | Every answer shows `📖 Source: Page X` — the exact PDF page used |
| **Clear history** | Click **🗑️ Clear Conversation** to start a new session |
| **Out-of-scope** | If the answer is not in the HR Policy, the bot says so honestly |

### Example Questions

| Question | Expected Result |
|---|---|
| “What is Nestlé’s training policy?” | Answer from Learning & Development section (Page 6) |
| “Who manages HR at Nestlé?” | Answer about shared HR responsibility (Pages 3–4) |
| “What are Nestlé’s working conditions?” | Answer from Employment & Working Conditions (Page 5) |
| “How does Nestlé handle employee relations?” | Answer from Employee Relations section (Page 7) |
| “What is the capital of France?” | Graceful fallback — not in the HR Policy |

---

## Architecture Overview

```
PDF File
  └─► PyPDFLoader          → 8 page Documents
        └─► TextSplitter   → ~20 overlapping chunks
              └─► Embeddings (all-MiniLM-L6-v2) → 384-dim vectors
                    └─► ChromaDB (in-memory vector store)

User Question (Gradio UI)
  └─► Embed query
        └─► ChromaDB similarity search (k=3) → top 3 chunks
              └─► RetrievalQA prompt + Claude
                    └─► Answer + Page citation → Gradio chatbot
```

---

## Project Files

| File | Description |
|---|---|
| `nestle_hr_chatbot.ipynb` | Main notebook — run cells top to bottom |
| `Dataset/the_nestle_hr_policy_pdf_2012.pdf` | Source document (8 pages) |
| `README.md` | This file |

---

## Running the Notebook Step by Step

1. Open `nestle_hr_chatbot.ipynb` in Jupyter
2. **Cell 2** — Install packages (run once)
3. **Cell 3** — Enter your Anthropic API key when prompted
4. **Cells 4–10** — Build the full RAG pipeline
5. **Cell 11** — Launch Gradio chat interface
6. Open `http://127.0.0.1:7860` in your browser and start asking questions
