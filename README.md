# Session 05 — Local RAG Assistant

A small terminal question-answering app for local research PDFs, Markdown, and
text files placed in `Docs/`. It uses local HuggingFace embeddings and a
persistent Chroma index; Groq is used only to generate chat responses. No
OpenAI API or hosted vector database is used.

The project also includes a Streamlit chat interface with a local document
uploader. The uploaded files and web-app index are kept separate from the
public repository and from the command-line app's index.

The original course PDFs and source-paper PDFs are intentionally not included
in this public repository. Add documents you have permission to use to `Docs/`;
PDFs in that folder are excluded by `.gitignore`.

## Requirements and setup (Windows PowerShell)

Python 3.11 is recommended. From this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Open `.env` and set `GROQ_API_KEY` to your own Groq key. Do not commit or share
that file. You may set `GROQ_MODEL` there to another model enabled for your
Groq account. The default is `llama-3.3-70b-versatile`. Embeddings run locally
with `sentence-transformers/all-MiniLM-L6-v2`; the first use downloads the model
to the HuggingFace cache. `EMBEDDING_MODEL` can override the model identifier.

If PowerShell blocks venv activation, allow it only in the current terminal and
activate again:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

## Run the Streamlit app

Launch the chat-style interface:

```powershell
python -m streamlit run src/streamlit_app.py
```

In the sidebar, upload PDF, Markdown, or TXT files, save them, and choose
**Build / refresh knowledge base**. The first indexing run downloads the local
embedding model if needed; later questions reuse the local index. Ask questions
in the chat box, expand retrieved passages to inspect the evidence, or clear the
chat from the sidebar.

Uploads are stored under `user_documents/`, and the web app has its own
persistent `streamlit_chroma_db/` index. Both paths are ignored by Git. The web
app's index is independent of the command-line `chroma_db/` index, so uploads
made in the UI do not change the CLI corpus.

## Run the command-line app

Rebuild the local vector index from all supported files in `Docs/`:

```powershell
python -m src.main --rebuild
```

Start the interactive assistant (requires the Groq key):

```powershell
python -m src.main
```

Ask questions until entering `exit` or `quit`. The first run downloads and
initializes the local embedding model. Later normal runs reuse `chroma_db/`
without re-indexing. Re-run with `--rebuild` after changing the corpus or when
you want to replace a damaged index. Rebuild validates the source documents
first, resets only this app's Chroma collection, and then indexes the chunks
again. If the index is unreadable, it falls back to replacing the specifically
named project `chroma_db/` directory.

Every successful question is appended to `qa_log.jsonl` with a UTC timestamp,
question, retrieved source/page pairs, full retrieved chunk text, and answer.
Groq request failures are also recorded with a failure status and no response
body; credentials are never written to the log.

## Architecture

- `Docs/` is the local document folder. Add supported documents you are
  authorized to use; PDF files remain untracked in this public repository.
- `src/loaders.py` selects `PyPDFLoader` for PDFs and `TextLoader` for Markdown
  and TXT. PDF pages are converted to human-readable 1-based page numbers.
  Markdown and TXT use page `1`. Unsupported or unreadable files are reported
  and skipped; indexing stops with a clear error if there is no readable text.
- `src/ingestion.py` splits loaded pages with
  `RecursiveCharacterTextSplitter` and stores chunks in local persistent
  Chroma. The 2,800-character chunk size is an approximate 700-token size for
  English prose (token counts vary by text); 350 characters of overlap is
  approximately 12.5%. Overlap carries a little context across adjacent chunks.
  Metadata is preserved; stable IDs and a fresh index on `--rebuild` prevent
  duplicate chunks. Chroma's anonymized telemetry is disabled.
- `src/rag_chain.py` retrieves the four nearest chunks using local
  `all-MiniLM-L6-v2` embeddings, then sends only those chunks and the question
  to `ChatGroq`. The prompt requests evidence-based answers, abstention when
  evidence is missing, and `[source:page]` citations. Citations not present in
  retrieved results are removed.
- `src/main.py` provides the terminal loop; `src/qa_log.py` writes append-only
  JSON Lines.
- `src/streamlit_app.py` provides a chat-style interface, local file uploads,
  index status, and retrieved-passage inspection. `src/uploads.py` validates
  extensions and stores uploads safely by basename.

## Tests

With the venv active:

```powershell
python -m pytest -q
```

Tests use deterministic local test embeddings and a mocked chat model, so
automated verification does not require sending documents to Groq or sharing an
API key. They check 1-based PDF page metadata, chunk metadata, top-four
retrieval, multi-chunk citations, answer abstention, index reuse/rebuild, and
JSONL appends. Upload tests verify safe filename handling, extension checks,
duplicate uploads, and replacing changed files.

### Verification performed for this submission

- `python -m pytest -q`: 8 tests passed.
- Built and rebuilt the real local index from the four provided PDFs; it
  contains 134 chunks and normal loading reuses those chunks.
- Ran four question paths (factual, multi-document, synthesis, and not found)
  with the real local embeddings and a test chat stub. All retrieved four
  chunks, citations were restricted to retrieved pages, and the missing-answer
  case abstained.
- Live Groq generation was not exercised because no valid API key is configured
  in this workspace. The assistant gives a clear setup message until one is
  added to `.env`.

## Project files

```text
Docs/                 Place your own supported local documents here
chroma_db/            CLI persistent local vector index
user_documents/       Streamlit uploads (local and Git-ignored)
streamlit_chroma_db/  Streamlit persistent vector index (Git-ignored)
src/                  Loaders, ingestion, RAG chain, CLI, Streamlit app, and QA logger
tests/                Focused local tests
qa_log.jsonl          Generated question/answer history
research_answers.md   Written answers to the four research questions
submission_report.pdf Short report and sample terminal output
```

The report can be regenerated with:

```powershell
python -m scripts.generate_report
```
