# Food Search and RAG Chatbot

A project for course 3 of the IBM RAG and Agentic AI Professional Certificate, adapted to run locally with OpenAI. It searches **185 food records** using Sentence Transformers embeddings, ChromaDB, and cosine similarity.

## Systems

| Script | Purpose |
| --- | --- |
| `interactive_search.py` | Semantic food search with ranked results. |
| `advanced_search.py` | Search with explicit cuisine and maximum-calorie filters. |
| `enhanced_rag_chatbot.py` | OpenAI-generated recommendations and comparisons using retrieved food records. |
| `system_comparison.py` | Compare retrieval, filtered retrieval, and real RAG generation with illustrative timings. |

Shared logic lives in `shared_functions.py`. The dataset is included as `FoodDataSet.json`, and package versions are pinned in `requirements.txt`.

## Setup (Windows PowerShell)

With `uv` installed, run these commands from the **repository root**:

```powershell
uv python install 3.11.17
uv venv --python 3.11.17 --seed .venv
.\.venv\Scripts\python.exe -m pip install -r .\food-similarity-search\requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip check
```

For the RAG chatbot and comparison script, create `.env` at the **repository root**:

```dotenv
OPENAI_API_KEY=your_api_key_here
```

The model is configured by `MODEL_ID` in `enhanced_rag_chatbot.py` (currently `gpt-6-luna`). Keep credentials in the ignored `.env` file.

## Run

From the repository root, enter the project folder:

```powershell
Set-Location .\food-similarity-search
```

Choose one application at a time:

```powershell
..\.venv\Scripts\python.exe interactive_search.py
..\.venv\Scripts\python.exe advanced_search.py
..\.venv\Scripts\python.exe enhanced_rag_chatbot.py
..\.venv\Scripts\python.exe system_comparison.py
```

Try `chocolate dessert` or `Italian comfort food`. Use `help` and `quit` in the basic and RAG interfaces; select `7` to exit advanced search.

## How it works and current scope

- All three systems use `all-MiniLM-L6-v2` embeddings and cosine similarity. The first use downloads the embedding model; ChromaDB collections are rebuilt in memory at each launch.
- Advanced search applies metadata filters. The RAG chatbot supplies retrieved records and the question to OpenAI for an explanation, with database-only fallback responses when generation fails.
- RAG does not automatically extract calorie/cuisine filters from natural language or include previous conversation turns in its prompt. Use advanced search for explicit constraints.
- Comparison timings exclude database setup; RAG timing includes retrieval and API generation. Fallback runs are labeled separately. These are single-run demonstrations, not a rigorous benchmark.
