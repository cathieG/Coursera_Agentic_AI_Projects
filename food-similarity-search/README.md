# Interactive Food Search and RAG Chatbot System

A project for course 3 in the IBM RAG and Agentic AI Professional Certificate series.

The application searches 185 food records through an interactive terminal interface. It uses Sentence Transformers embeddings and ChromaDB to find foods by meaning. The shared module also supports cuisine and calorie filters. Separate filtered-search and RAG chatbot interfaces will be added in later course tasks.

## Project files

| File | Purpose |
| --- | --- |
| `interactive_search.py` | Terminal interface, commands, result display, and related search suggestions. |
| `shared_functions.py` | Dataset loading, collection setup, embedding generation, and basic or filtered search. |
| `FoodDataSet.json` | Food names, descriptions, ingredients, cuisines, calories, and other attributes. |
| `requirements.txt` | Exact versions of installed packages and their dependencies. |
| `.gitignore` | Excludes local environments, caches, and compiled Python files from Git. |

## Setup on Windows

The project was developed with Python **3.11.17** and CPU PyTorch. With `uv` installed, open PowerShell in the repository root and run:

```powershell
uv python install 3.11.17
uv venv --python 3.11.17 --seed .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip check
```

The explicit interpreter path uses the project's virtual environment without requiring activation. The extra package index provides the CPU PyTorch build pinned in `requirements.txt`.

The dataset is included in the repository. Its original [course download](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/sN1PIR8qp1SJ6K7syv72qQ/FoodDataSet.json) is also available.

## Run the food search

From the repository root:

```powershell
.\.venv\Scripts\python.exe interactive_search.py
```

The application loads the dataset and generates embeddings before displaying its search prompt. The first run downloads the `all-MiniLM-L6-v2` model and requires internet access.

Try queries such as `chocolate dessert`, `Italian food`, `sweet treats`, or `baked goods`.

| Input | Action |
| --- | --- |
| Food name or description | Display up to five recommendations. |
| `help` or `h` | Show search examples and commands. |
| `quit`, `exit`, or `q` | Exit the application. |
| Ctrl+C | Interrupt the input loop and exit. |

## How it works

1. Load and normalize the food records from JSON.
2. Combine each food's attributes into searchable text.
3. Generate embeddings and store them with documents and metadata in ChromaDB.
4. Embed each query, retrieve similar foods, and display their details.

Higher cosine similarity scores indicate closer embedding matches. The CLI uses semantic search; a phrase such as `low calorie` does not enforce a numerical calorie limit. Strict cuisine and calorie constraints are available through `perform_filtered_similarity_search()` in the shared module.

ChromaDB currently uses in-memory storage. Each application launch rebuilds the collection and embeddings.

## Dependency reproducibility

After intentionally changing dependencies in a working environment, update the snapshot:

```powershell
.\.venv\Scripts\python.exe -m pip freeze | Set-Content -Encoding utf8 requirements.txt
```

Commit `requirements.txt` with the source files. Keep `.venv/`, `.python/`, and `.uv-cache/` out of Git. The current requirements include `posthog==5.4.0` to address the telemetry compatibility issue encountered with the course's ChromaDB version.
