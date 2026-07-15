1. System Architecture
### Architecture Flow
```mermaid
graph TD
    A[Developer/User] -->|Upload File/Code| B(FastAPI Server)
    A -->|Natural Language Query| B
    B -->|Process Document| C{LangChain Orchestration}
    C -->|Extract & Chunk| D[PyPDF / TextLoader]
    D -->|Text Chunks| E[Google Gemini Embeddings]
    E -->|Vector Math| F[(ChromaDB Vector Store)]
    B -->|Search Query| C
    C -->|Fetch Top-K Chunks| F
    C -->|Prompt + Context| G[Google Gemini LLM]
    G -->|Generated Answer| B