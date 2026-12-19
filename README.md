# GenAI using LangChain

A collection of hands-on scripts and mini-apps exploring Generative AI workflows with LangChain, Groq, and Hugging Face.

## Topics Covered

- **Models & Inference:** Chat models via Groq (`langchain-groq` using `openai/gpt-oss-20b` and `llama-3.3-70b-versatile`) and Hugging Face (`HuggingFaceEndpoint`, `HuggingFacePipeline`).
- **Embeddings:** Local sentence embeddings using `sentence-transformers/all-MiniLM-L6-v2` and cosine similarity.
- **Prompts & Chat History:** `PromptTemplate`, `ChatPromptTemplate`, `MessagesPlaceholder`, and prompt serialization (`template.json`).
- **Output Parsers & Structured Output:** `StrOutputParser`, `JsonOutputParser`, `PydanticOutputParser`, and schema-validated outputs with Pydantic / `TypedDict`.
- **LCEL & Runnables:** Composing chains with `|` using `RunnableSequence`, `RunnableParallel`, `RunnablePassthrough`, `RunnableLambda`, and `RunnableBranch`.
- **Document Loaders:** Loading local text files and web pages with `TextLoader`, `DirectoryLoader`, and `WebBaseLoader` (BeautifulSoup).
- **Mini-Apps:** A Streamlit research paper summarization app built with `PromptTemplate` and `ChatGroq`.

## Tech Stack

- Python 3.11+
- `langchain-core`, `langchain-groq`, `langchain-huggingface`, `langchain-community`
- `sentence-transformers`, `python-dotenv`, `beautifulsoup4`, `streamlit`

## Setup

1. Clone the repository:
   ```bash
   git clone [https://github.com/Incredible0508/genAi_using_langchain.git](https://github.com/Incredible0508/genAi_using_langchain.git)
   cd genAi_using_langchain
