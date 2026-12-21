# AI Financial Support Assistant using RAG and Agentic AI

An AI-powered financial support assistant built with **LangChain**, **LangGraph**, **ChromaDB**, **OpenAI**, and **Streamlit**. It answers customer questions about debt and credit using two official CFPB financial education PDF booklets via Retrieval-Augmented Generation (RAG) and performs deterministic arithmetic calculations through a safe Python calculator tool.

## Business Problem

A financial support organization receives customer questions related to debt and credit (such as managing debt, prioritizing payments, understanding credit reports, disputing errors, improving credit scores, and calculating debt-to-income ratios). Customers previously had to manually search lengthy financial education booklets for answers.

This assistant:
- Understands the user's financial question.
- Uses an AI agent to decide whether document retrieval (`search_financial_documents`) or mathematical calculation (`calculate`) is required.
- Retrieves relevant context from the provided PDF documents and grounds responses in those sources.
- Performs deterministic Python calculations when requested.
- Avoids fabricating unsupported financial information or missing values.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python (developed and tested on Python 3.13.3; compatible with Python 3.11+) |
| User interface | Streamlit |
| PDF processing | PyPDFLoader (`langchain-community`) |
| PDF library | pypdf |
| Text chunking | RecursiveCharacterTextSplitter (`langchain-text-splitters`) |
| Embeddings | OpenAI `text-embedding-3-small` |
| LLM | OpenAI (`OPENAI_CHAT_MODEL`, e.g., `gpt-4o-mini`) |
| Vector database | ChromaDB (`langchain-chroma`, `chromadb`) |
| RAG framework | LangChain |
| Agent framework | LangGraph |
| Calculator | Native Python (`ast` safe arithmetic evaluator) |
| Environment configuration | `python-dotenv` |

## System Architecture

```text
User Question
      |
      v
Streamlit Application (app.py)
      |
      v
LangGraph AI Agent (agent.py)
      |
      v
LLM Tool Selection (OpenAI)
      |
      +--------------------------+
      |                          |
      v                          v
Document Search Tool       Calculator Tool
(search_financial_documents) (calculate)
      |                          |
      v                          v
ChromaDB Retriever         Python AST Calculation
(retriever.py)             (tools.py)
      |                          |
      v                          v
Retrieved PDF Context      Calculation Result
      |                          |
      +------------+-------------+
                   |
                   v
          LLM Response Generation
                   |
                   v
              Final Answer
                   |
                   v
           Streamlit Application
```

## Dataset Information

Only the two provided CFPB (*Your Money, Your Goals*) educational PDFs in `data/` are used as the RAG knowledge base:

1. `data/bcfp_your-money-goals_debt_booklet_print.pdf` (22 pages) — Covers understanding debt, organizing debts, prioritizing payments, debt repayment plans, and dealing with debt collectors.
2. `data/cfpb_ymyg_want-credit-to-work-for-you_booklet_print.pdf` (22 pages) — Covers credit reports, checking reports, disputing errors, building/improving credit, credit scores, and identity theft.

## Project Folder Structure

```text
Fintech Ai Assistant/
│
├── data/
│   ├── bcfp_your-money-goals_debt_booklet_print.pdf
│   └── cfpb_ymyg_want-credit-to-work-for-you_booklet_print.pdf
│
├── vector_store/
│
├── config.py
├── ingestion.py
├── retriever.py
├── tools.py
├── prompts.py
├── agent.py
├── app.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Environment Variable Configuration

A valid OpenAI API key and active billing credits are required **before** running document ingestion and starting the Streamlit application.

Create `.env` from `.env.example` and fill in your OpenAI API key and model names:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

CHROMA_PERSIST_DIRECTORY=./vector_store
CHROMA_COLLECTION_NAME=financial_documents
```

## Installation Instructions (Windows PowerShell)

1. Create a virtual environment:

```powershell
python -m venv venv
```

2. Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

4. Create environment configuration:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and add your OpenAI API key (`OPENAI_API_KEY`) and desired model names.

## Document Ingestion

Run the ingestion script separately before launching the web app:

```powershell
python ingestion.py
```

This loads both PDFs from `data/`, cleans whitespace, splits text into chunks (`chunk_size=1000`, `chunk_overlap=200`) with 1-based page numbers, generates OpenAI embeddings, and persists them into `vector_store/`. Re-running `python ingestion.py` replaces the existing collection cleanly without duplicating chunks.

## Running the Application

Start the Streamlit app:

```powershell
streamlit run app.py
```

## Example Questions

- **Debt management:** *"What are some ways to manage debt?"*
- **Credit improvement:** *"How can I improve my credit score?"*
- **Credit report disputes:** *"What should I do if I find an error in my credit report?"*
- **Debt-to-income calculation:** *"My monthly income is $5,000 and my monthly debt payments are $1,500. Calculate my debt-to-income ratio."*
- **Missing calculation input:** *"My monthly income is $5,000. Calculate my debt-to-income ratio."* (The assistant asks for monthly debt payments rather than assuming a value.)
- **Unsupported topic:** *"Which stock should I buy tomorrow?"* (The assistant informs you that sufficient information is not available in the provided documents.)
- **Invalid calculation:** *"Calculate 1500 / 0."* (Returns a clear division-by-zero error without crashing.)

## Project Limitations

- Knowledge is strictly limited to the two provided CFPB booklets covering US consumer debt and credit education; content is not personalized financial advice or verified current regulation.
- Requires a valid OpenAI API key (`OPENAI_API_KEY`) configured in `.env`.
- Chat history is maintained only for the active Streamlit browser session (no long-term database persistence).
- Uses simple top-4 (`k=4`) semantic vector similarity search without hybrid search or reranking.
