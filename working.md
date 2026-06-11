# RAG Application Architecture Overview

This document explains the current Flask-based RAG application as internal onboarding and architecture documentation. It is based directly on the current codebase:

- `app.py`
- `app_hf.py`
- `etl.py`
- `database.py`
- `templates/index.html`
- `requirements.txt`

The project currently supports two related RAG application paths:

1. A Gemini-backed path in `app.py`.
2. A HuggingFace/Qwen-backed path in `app_hf.py`.

The HuggingFace/Qwen path is the one that most closely matches the requested stack: Pinecone vector database, local Qwen2.5 Instruct model, HuggingFace embeddings, multi-question query support, PDF ingestion and chunking, and retrieval-augmented generation.

Where behavior is not explicit in the code, this document states the likely intent.

---

# 1. Project Overview

The application is a document question-answering proof of concept for HR policy documents. A user uploads a policy document, the application extracts text, splits the text into retrieval-friendly chunks, embeds each chunk, and stores those vectors in Pinecone. Later, when a user asks a question, the application embeds the question, retrieves relevant chunks from Pinecone, builds a strict RAG prompt, sends that prompt to a language model, and renders the answer with the retrieved source chunks.

At a high level:

```text
Upload document
  -> extract text
  -> normalize text
  -> split into chunks
  -> embed chunks
  -> store vectors + metadata in Pinecone

Ask question
  -> split compound question into self-contained questions
  -> embed each question
  -> retrieve matching chunks from Pinecone
  -> rerank/filter snippets
  -> build isolated context blocks
  -> generate answer with LLM
  -> render answer and retrieved chunks
```

The project has two execution modes:

```text
Gemini route family
  app.py
  /upload
  /ask
  Gemini embeddings
  Gemini generation
  Pinecone index: PINECONE_INDEX_NAME

HuggingFace/Qwen route family
  app_hf.py
  /hf/upload
  /hf/ask
  SentenceTransformer embeddings
  Local Qwen2.5 generation
  Pinecone index: HF_PINECONE_INDEX_NAME
```

The application is intentionally conservative during generation. The answer prompt tells the model to use only retrieved context and return `Information not found in the database.` when context is missing or insufficient. The parser also overrides answers to the same not-found response when a split question has no retrieved snippets.

---

# 2. High-Level Architecture

## Main Layers

```text
Browser / HTML form
        |
        v
Flask routes
        |
        +-- Upload route
        |     |
        |     v
        |   ETL pipeline
        |     |
        |     +-- document extraction
        |     +-- text normalization
        |     +-- chunking
        |     +-- embedding
        |     +-- Pinecone upsert
        |
        +-- Ask route
              |
              v
            RAG orchestration
              |
              +-- question splitting
              +-- query embedding
              +-- Pinecone retrieval
              +-- app-level reranking
              +-- context assembly
              +-- answer generation
              +-- response parsing
              +-- Jinja rendering
```

## Flask App Layer

There are two Flask apps:

- `app.py` defines the Gemini-backed app.
- `app_hf.py` defines the HuggingFace/Qwen-backed app.

Both apps render the same template, `templates/index.html`. The template uses Flask endpoint names rather than hardcoded URLs, so the same HTML works for both route families:

- In `app.py`, `url_for('upload_document')` resolves to `/upload`.
- In `app_hf.py`, `url_for('upload_document')` resolves to `/hf/upload`.

Important Flask routes:

```text
app.py
  GET  /
  POST /upload
  POST /ask

app_hf.py
  GET  /
  GET  /hf
  POST /hf/upload
  POST /hf/ask
```

`app_hf.py` imports `app.py` as `gemini_app` and reuses many utility functions from it. This is convenient for the POC, but it also means `app.py` is serving two roles:

1. A runnable Flask application.
2. A shared RAG orchestration library.

That coupling matters for future refactors.

## Ingestion Pipeline

The ingestion pipeline lives mostly in `etl.py`.

```text
Uploaded file
  -> etl.detect_mime_type()
  -> save to uploads/<uuid>-<filename>
  -> etl.index_gemini_document() or etl.index_hf_document()
  -> etl._extract_document()
  -> etl.extract_pages_for_indexing()
  -> etl.split_pages_into_chunks()
  -> etl.embed_texts() or etl.embed_hf_texts()
  -> etl.build_gemini_vectors() or etl.build_hf_vectors()
  -> database.upsert_vectors()
```

The application supports two extraction modes:

- `RAG_ONLY=True`: only PDFs with embedded/selectable text are allowed. Text extraction uses `pypdf`.
- `RAG_ONLY=False`: PDFs and images are accepted. Text extraction uses Google Document AI.

## Embedding Pipeline

There are two embedding implementations:

```text
Gemini path
  etl.embed_texts()
  model: GEMINI_EMBEDDING_MODEL
  default: gemini-embedding-2

HuggingFace path
  etl.embed_hf_texts()
  model: SENTENCE_TRANSFORMER_MODEL
  default: sentence-transformers/all-MiniLM-L6-v2
```

Document chunks and query questions must use compatible embedding models and vector dimensions. The code keeps Gemini and HuggingFace vectors in separate Pinecone indexes by default:

```text
PINECONE_INDEX_NAME      default: hr-policy-rag
HF_PINECONE_INDEX_NAME   default: hr-policy-rag-hf
```

This is an important design choice. It prevents dimension conflicts and similarity-quality issues when using different embedding models.

## Vector Storage

`database.py` owns Pinecone access:

- It creates indexes on demand during upsert.
- It waits for newly created indexes to become ready.
- It deletes old vectors for the same `source_filename` before inserting new vectors.
- It batches upserts.
- It converts Pinecone matches into the snippet shape expected by the RAG layer and frontend.

Pinecone stores:

- vector id
- embedding values
- source filename
- document id
- chunk index
- chunk text
- page labels
- heading metadata
- model metadata on the HF path

## Retrieval Pipeline

Retrieval starts from an embedded question.

```text
question embedding
  -> database.retrieve_relevant_chunks() or database.retrieve_hf_relevant_chunks()
  -> database.query_snippets()
  -> Pinecone top_k query
  -> snippet dictionaries
  -> app.rerank_snippets()
  -> app.filter_snippets_by_relevance()
```

Pinecone provides initial vector similarity. `app.py` then applies lightweight app-level reranking using:

- normalized vector score
- lexical overlap between question terms and chunk text
- lexical overlap between question terms and heading text

The final kept snippets are filtered by `MIN_RETRIEVAL_SCORE`.

## LLM Generation Pipeline

Generation is deliberately batched across split questions. Instead of calling the answer LLM once per split question, the application builds one structured prompt containing every split question and its own context block.

```text
question_contexts
  -> build_structured_rag_prompt()
  -> answer_all_questions_once()
  -> LLM response
  -> parse_structured_responses()
  -> formatted answer
```

For Gemini:

```text
app.answer_all_questions_once()
  -> google.genai Client
  -> client.models.generate_content()
```

For Qwen:

```text
app_hf.answer_all_questions_once()
  -> app_hf.run_qwen()
  -> app_hf.get_qwen_model()
  -> transformers AutoTokenizer / AutoModelForCausalLM
  -> model.generate()
```

## Frontend Rendering Flow

`templates/index.html` renders:

- upload form
- question form
- flash messages
- answer block
- retrieved source chunk summary
- detailed retrieved snippets with score and rerank score

The frontend is server-rendered. There is no JavaScript-driven state, no streaming output, and no client-side retrieval logic.

## Clear Request Lifecycle

```text
POST /hf/ask or POST /ask
  |
  v
Read form field: question
  |
  v
Split compound question
  |
  v
Embed split questions
  |
  v
For each split question:
  query Pinecone
  rerank snippets
  threshold snippets
  store question + snippets
  |
  v
Build one structured prompt
  |
  v
Generate one model response
  |
  v
Parse QUESTION N sections
  |
  v
Render index.html with answer + snippets
```

---

# 3. End-to-End Request Flow

This section traces the ask flow from user question to rendered answer.

## Gemini Ask Flow: `POST /ask`

Primary function:

```text
app.ask_question()
```

Call chain:

```text
app.ask_question()
  -> split_user_questions(question)
     -> split_user_questions_with_gemini(question)
        -> build_question_split_prompt(question)
        -> genai.Client(...).models.generate_content(...)
        -> parse_question_split_response(response.text)
     -> normalize_split_questions(raw_questions)
     -> log_split_questions(questions)

  -> etl.embed_texts(questions, task_type="RETRIEVAL_QUERY")
     -> genai.Client(...).models.embed_content(...)
     -> read_embedding_response(...)
     -> get_embedding_values(...)

  -> build_question_contexts(questions, question_embeddings, retrieve_relevant_chunks)
     -> retrieve_relevant_chunks(question_embedding, sub_question)
        -> database.retrieve_relevant_chunks(question_embedding, RERANK_CANDIDATE_COUNT)
           -> database.query_snippets(...)
              -> database.get_pinecone_index(...)
              -> index.query(...)
              -> snippet dictionaries
        -> rerank_snippets(snippets, sub_question, top_k=TOP_K)
     -> filter_snippets_by_relevance(snippets)
     -> dedupe_snippets(all_snippets)

  -> answer_all_questions_once(question_contexts)
     -> build_structured_rag_prompt(question_contexts)
        -> build_structured_prompt_with_context_limit(...)
           -> build_context(snippets)
              -> source_chunk_label(snippet)
              -> truncate_text(...)
     -> genai.Client(...).models.generate_content(...)

  -> parse_structured_responses(response_text, question_contexts)
     -> clean_answer(answer_text)
        -> strip_source_section(answer)
     -> normalize_not_found_answer(answer)

  -> format_multi_question_answer(question_answers) when needed
  -> render_template("index.html", ...)
```

## HuggingFace/Qwen Ask Flow: `POST /hf/ask`

Primary function:

```text
app_hf.ask_question()
```

Call chain:

```text
app_hf.ask_question()
  -> gemini_app.split_user_questions(
       question,
       llm_splitter=split_user_questions_with_qwen,
     )
     -> app_hf.split_user_questions_with_qwen(question)
        -> app_hf.run_qwen(gemini_app.build_question_split_prompt(question), ...)
           -> app_hf.get_qwen_model()
           -> tokenizer.apply_chat_template(...)
           -> tokenizer(..., truncation=True, max_length=QWEN_MAX_INPUT_TOKENS)
           -> model.generate(...)
        -> gemini_app.parse_question_split_response(response_text)
     -> gemini_app.normalize_split_questions(raw_questions)

  -> etl.embed_hf_texts(questions)
     -> etl.get_sentence_transformer()
     -> SentenceTransformer.encode(...)

  -> gemini_app.build_question_contexts(
       questions,
       question_embeddings,
       app_hf.retrieve_relevant_chunks,
       log=logger,
     )
     -> app_hf.retrieve_relevant_chunks(question_embedding, sub_question)
        -> database.retrieve_hf_relevant_chunks(...)
           -> database.query_snippets(...)
        -> gemini_app.rerank_snippets(...)
     -> gemini_app.filter_snippets_by_relevance(...)
     -> gemini_app.dedupe_snippets(...)

  -> app_hf.answer_all_questions_once(question_contexts)
     -> gemini_app.build_structured_rag_prompt(question_contexts)
     -> app_hf.run_qwen(prompt, ...)

  -> gemini_app.parse_structured_responses(response_text, question_contexts)
  -> gemini_app.format_multi_question_answer(...) when needed
  -> render_template("index.html", ...)
```

## Request Flow Diagram

```text
User Question
    |
    v
Flask ask route
    |
    v
Question splitting
    |
    +-- Gemini path: split_user_questions_with_gemini()
    |
    +-- HF path: split_user_questions_with_qwen()
    |
    v
List[str] split questions
    |
    v
Query embedding
    |
    +-- Gemini path: etl.embed_texts(..., RETRIEVAL_QUERY)
    |
    +-- HF path: etl.embed_hf_texts(...)
    |
    v
List[vector] question embeddings
    |
    v
Per-question retrieval
    |
    +-- database.query_snippets()
    +-- Pinecone vector search
    +-- rerank_snippets()
    +-- filter_snippets_by_relevance()
    |
    v
question_contexts
    |
    v
Structured RAG prompt
    |
    v
LLM answer generation
    |
    +-- Gemini model
    |
    +-- local Qwen2.5 model
    |
    v
parse_structured_responses()
    |
    v
render_template("index.html")
```

---

# 4. Core Modules and Responsibilities

## `app.py`

`app.py` is the Gemini-backed Flask application and the shared orchestration module for both application variants.

Responsibilities:

- Define the main Flask app.
- Configure upload directory and runtime options.
- Serve the main page.
- Handle upload and ask requests for the Gemini path.
- Split user questions with Gemini.
- Rerank retrieved snippets.
- Build per-question context blocks.
- Build structured RAG prompts.
- Call Gemini for answer generation.
- Parse structured model responses.
- Provide shared helpers reused by `app_hf.py`.

Important functions:

- `read_bool_env()`
- `rerank_snippets()`
- `retrieve_relevant_chunks()`
- `filter_snippets_by_relevance()`
- `build_context()`
- `build_question_contexts()`
- `build_question_split_prompt()`
- `parse_question_split_response()`
- `split_user_questions_with_gemini()`
- `split_user_questions()`
- `dedupe_snippets()`
- `build_structured_rag_prompt()`
- `parse_structured_responses()`
- `answer_all_questions_once()`
- `upload_document()`
- `ask_question()`

Interactions:

```text
app.py
  -> etl.py for extraction, chunking, Gemini embeddings, indexing
  -> database.py for retrieval
  -> Google Gemini API for question splitting and generation
  -> templates/index.html for rendering
```

Architectural note:

`app.py` contains both Flask route handlers and reusable domain logic. Because `app_hf.py` imports it as `gemini_app`, changing top-level configuration or shared helper behavior in `app.py` can affect the HF app as well.

## `app_hf.py`

`app_hf.py` is the HuggingFace/Qwen-backed Flask application.

Responsibilities:

- Define the `/hf` route family.
- Use HuggingFace SentenceTransformer embeddings.
- Use a local Qwen2.5 Instruct model for question splitting and answer generation.
- Use the shared RAG orchestration utilities from `app.py`.
- Store and retrieve vectors from the HF-specific Pinecone index.

Important functions:

- `retrieve_relevant_chunks()`
- `get_qwen_model()`
- `run_qwen()`
- `split_user_questions_with_qwen()`
- `answer_all_questions_once()`
- `upload_document()`
- `ask_question()`

Interactions:

```text
app_hf.py
  -> app.py as gemini_app for shared RAG helpers
  -> etl.py for extraction, chunking, HF embeddings, indexing
  -> database.py for HF Pinecone retrieval
  -> transformers / torch for local Qwen generation
  -> templates/index.html for rendering
```

Architectural note:

The local Qwen model and tokenizer are cached in module-level globals:

```text
_qwen_tokenizer
_qwen_model
```

This avoids reloading the model on every request inside a single process, but each separate process would load its own model copy.

## `etl.py`

`etl.py` owns the ingestion, extraction, chunking, embedding, and vector-building pipeline.

Responsibilities:

- Detect supported file types.
- Extract text from PDFs through `pypdf` in RAG-only mode.
- Extract text from PDFs/images through Google Document AI when RAG-only mode is disabled.
- Normalize extracted text.
- Preserve page information.
- Detect simple headings.
- Split text into page-aware chunks.
- Generate embeddings with Gemini or HuggingFace.
- Build Pinecone vector payloads.
- Call `database.upsert_vectors()` to index documents.

Important data classes:

- `TextPage`
- `TextChunk`
- `TextUnit`
- `IndexedDocumentResult`

Important functions:

- `detect_mime_type()`
- `normalize_extracted_text()`
- `extract_pages_with_document_ai()`
- `extract_pdf_pages()`
- `extract_pages_for_indexing()`
- `split_page_text_into_units()`
- `split_pages_into_chunks()`
- `build_gemini_vectors()`
- `build_hf_vectors()`
- `embed_texts()`
- `embed_hf_texts()`
- `index_gemini_document()`
- `index_hf_document()`

Interactions:

```text
etl.py
  -> Google Document AI for OCR/layout extraction
  -> pypdf for embedded PDF text extraction
  -> Google Gemini embedding API
  -> sentence-transformers for local embeddings
  -> database.py for Pinecone upsert
```

## `database.py`

`database.py` owns all Pinecone-specific operations.

Responsibilities:

- Read Pinecone configuration from environment variables.
- Create Pinecone client.
- Create indexes on demand during ingestion.
- Wait for new indexes to become ready.
- Delete existing vectors for a source filename before re-indexing.
- Batch upserts.
- Query vectors.
- Normalize SDK result shapes into app snippet dictionaries.

Important functions:

- `get_pinecone_index()`
- `clear_existing_source_vectors()`
- `upsert_vectors()`
- `query_snippets()`
- `retrieve_relevant_chunks()`
- `retrieve_hf_relevant_chunks()`

Interactions:

```text
database.py
  -> Pinecone SDK
  <- etl.py calls upsert_vectors()
  <- app.py/app_hf.py call retrieval wrappers
```

## `templates/index.html`

`templates/index.html` is the shared server-rendered frontend.

Responsibilities:

- Render upload form.
- Render question form.
- Render flashed success/error messages.
- Render generated answer.
- Render retrieved source summary.
- Render full retrieved chunks and retrieval scores.

The template expects these variables:

- `rag_only`
- `question`
- `answer`
- `snippets`

It relies on Flask endpoint names:

- `upload_document`
- `ask_question`

This lets both Flask apps reuse the same template even though the actual URLs differ.

## `requirements.txt`

Main dependencies:

- `Flask`
- `python-dotenv`
- `google-cloud-documentai`
- `google-genai`
- `pinecone`
- `pypdf`
- `werkzeug`
- `sentence-transformers`
- `transformers`
- `torch`

The requirements are currently unpinned, which makes the runtime sensitive to future package changes.

---

# 5. Important Functions Deep Dive

## `app.ask_question()`

Purpose:

Handles the main Gemini-backed question-answer request.

Inputs:

- `request.form["question"]`

Outputs:

- Rendered `index.html` with `question`, `answer`, and `snippets`.
- Redirect with flash error if the request fails.

Side effects:

- Calls external Gemini APIs.
- Calls Pinecone.
- Logs timing information.
- Flashes user-facing error messages.

Dependencies:

- `split_user_questions()`
- `etl.embed_texts()`
- `build_question_contexts()`
- `retrieve_relevant_chunks()`
- `answer_all_questions_once()`
- `parse_structured_responses()`
- `format_multi_question_answer()`

Performance impact:

This is the critical online request path. It performs at least:

- one LLM call for question splitting
- one embedding operation for all split questions
- one Pinecone query per split question
- one LLM call for answer generation

Likely slow components are question splitting, remote embedding calls, Pinecone retrieval across multiple questions, and final generation.

## `app_hf.ask_question()`

Purpose:

Handles the HuggingFace/Qwen-backed question-answer request.

Inputs:

- `request.form["question"]`

Outputs:

- Rendered `index.html` with `question`, `answer`, and `snippets`.
- Redirect with flash error if the request fails.

Side effects:

- Lazily loads local Qwen model on first request.
- Uses local compute for question splitting and generation.
- Calls Pinecone.
- Logs timing information.

Dependencies:

- `gemini_app.split_user_questions()`
- `split_user_questions_with_qwen()`
- `etl.embed_hf_texts()`
- `gemini_app.build_question_contexts()`
- `retrieve_relevant_chunks()`
- `answer_all_questions_once()`
- `gemini_app.parse_structured_responses()`

Performance impact:

The first request can be much slower because `get_qwen_model()` loads the tokenizer and model. On CPU, local generation can dominate total latency. The app also calls Qwen twice: once for splitting and once for answering.

## `etl.index_gemini_document()`

Purpose:

Indexes an uploaded document into the Gemini Pinecone index.

Inputs:

- `file_path`
- `original_filename`
- `mime_type`
- `rag_only`

Outputs:

- `IndexedDocumentResult`

Side effects:

- Extracts text through Google Document AI or `pypdf`.
- Generates embeddings through Gemini.
- Creates/upserts vectors in Pinecone.
- Deletes prior vectors with the same `source_filename` before upsert.

Dependencies:

- `_extract_document()`
- `_chunk_document()`
- `embed_texts()`
- `build_gemini_vectors()`
- `database.upsert_vectors()`

Performance impact:

This is the critical ingestion path. The slowest parts are likely Document AI extraction, embedding all chunks, and Pinecone upsert.

## `etl.index_hf_document()`

Purpose:

Indexes an uploaded document into the HuggingFace-specific Pinecone index.

Inputs:

- `file_path`
- `original_filename`
- `mime_type`
- `rag_only`
- `llm_model`

Outputs:

- `IndexedDocumentResult`

Side effects:

- Extracts text through Google Document AI or `pypdf`.
- Loads/calls the SentenceTransformer model.
- Creates/upserts vectors in the HF Pinecone index.
- Deletes prior vectors with the same `source_filename` before upsert.

Dependencies:

- `_extract_document()`
- `_chunk_document()`
- `embed_hf_texts()`
- `build_hf_vectors()`
- `database.upsert_vectors()`

Performance impact:

HF embedding is local and batched, so it avoids remote embedding latency. However, first use may load the SentenceTransformer model, and CPU-only embedding can still be slow for large documents.

## `etl.extract_pages_for_indexing()`

Purpose:

Chooses the extraction backend based on `rag_only`.

Inputs:

- `file_path`
- `mime_type`
- `rag_only`

Outputs:

```text
(pages, extraction_source, total_pages)
```

Side effects:

- May call Google Document AI.
- May read and parse the PDF locally.

Dependencies:

- `extract_pdf_pages()`
- `extract_pages_with_document_ai()`

Performance impact:

Document AI calls are network-bound and potentially slow. `pypdf` parsing is local and typically faster, but it only works when text is embedded/selectable.

## `etl.extract_pdf_pages()`

Purpose:

Extracts selectable text from PDF pages without OCR.

Inputs:

- `file_path`

Outputs:

```text
(List[TextPage], total_pages)
```

Side effects:

- Reads the PDF from disk.
- Attempts empty-password decrypt for encrypted PDFs.

Dependencies:

- `pypdf.PdfReader`
- `normalize_extracted_text()`

Performance impact:

Usually cheaper than Document AI. Quality depends on PDF text layer quality.

## `etl.extract_pages_with_document_ai()`

Purpose:

Uses Google Document AI to OCR/process uploaded PDFs or images.

Inputs:

- `file_path`
- `mime_type`

Outputs:

```text
(List[TextPage], total_pages)
```

Side effects:

- Requires Google Cloud environment variables.
- Reads file bytes.
- Sends document content to Document AI.

Dependencies:

- `GOOGLE_CLOUD_PROJECT_ID`
- `GOOGLE_DOCUMENTAI_LOCATION`
- `GOOGLE_DOCUMENTAI_PROCESSOR_ID`
- `GOOGLE_APPLICATION_CREDENTIALS`
- `google.cloud.documentai`

Performance impact:

Can be one of the slowest ingestion steps. It is network-bound and service-dependent.

## `etl.split_pages_into_chunks()`

Purpose:

Creates page-aware, heading-aware text chunks with overlap.

Inputs:

- `pages`
- `chunk_size`, default `CHUNK_SIZE`
- `overlap`, default `CHUNK_OVERLAP`

Outputs:

- `List[TextChunk]`

Side effects:

- None.

Dependencies:

- `split_page_text_into_units()`
- `section_key()`
- `chunk_units_length()`
- `build_text_chunk()`
- `select_overlap_units()`

Performance impact:

Usually fast compared with OCR, embedding, and LLM generation. Retrieval quality depends heavily on this function.

Important behavior:

- Maintains `h1` and `h2` across pages.
- Splits paragraphs into smaller units if needed.
- Starts a new chunk when heading section changes.
- Adds overlap from previous units when chunks overflow.
- Caps overlap to less than the chunk size.

## `etl.split_page_text_into_units()`

Purpose:

Converts normalized page text into smaller `TextUnit` items with heading metadata.

Inputs:

- `page_text`
- `page_number`
- `chunk_size`
- current `h1` and `h2`

Outputs:

```text
(List[TextUnit], current_h1, current_h2)
```

Side effects:

- None.

Dependencies:

- `normalize_extracted_text()`
- `classify_heading_line()`
- `normalize_heading_text()`
- `split_long_text()`

Performance impact:

Low. It is important for retrieval precision because it determines heading metadata used later by reranking and frontend labels.

## `etl.classify_heading_line()`

Purpose:

Heuristically detects headings from text lines.

Inputs:

- `line`

Outputs:

- `"h1"`
- `"h2"`
- `None`

Side effects:

- None.

Dependencies:

- `NUMBERED_HEADING_RE`
- `NAMED_HEADING_RE`
- `count_capitalized_words()`

Architectural impact:

This function influences chunk boundaries and reranking. False heading detection can fragment content incorrectly; missed headings reduce metadata usefulness.

## `etl.embed_texts()`

Purpose:

Generates Gemini embeddings for document chunks or query questions.

Inputs:

- `texts`
- `task_type`, default `"RETRIEVAL_DOCUMENT"`
- `progress_label`

Outputs:

- `List[List[float]]`

Side effects:

- Calls Gemini embedding API.
- Logs progress.

Dependencies:

- `GEMINI_API_KEY`
- `GEMINI_EMBEDDING_MODEL`
- `google.genai`
- `read_embedding_response()`

Performance impact:

High. For model names containing `gemini-embedding-2`, the code embeds one text item per API call. For other Gemini embedding models, it batches based on `EMBEDDING_BATCH_SIZE`.

Important detail:

The function uses `task_type="RETRIEVAL_DOCUMENT"` for indexing and `task_type="RETRIEVAL_QUERY"` for user questions. That is the correct conceptual split for retrieval embeddings.

## `etl.embed_hf_texts()`

Purpose:

Generates local HuggingFace embeddings for document chunks or query questions.

Inputs:

- `texts`
- `progress_label`

Outputs:

- `List[List[float]]`

Side effects:

- Lazily loads a SentenceTransformer model.
- Logs progress.

Dependencies:

- `SENTENCE_TRANSFORMER_MODEL`
- `sentence_transformers.SentenceTransformer`

Performance impact:

Medium to high depending on model size, hardware, and document size. It batches by `EMBEDDING_BATCH_SIZE` and normalizes embeddings.

Important detail:

Embeddings are normalized:

```text
normalize_embeddings=True
```

This pairs well with cosine similarity in Pinecone.

## `database.upsert_vectors()`

Purpose:

Creates a Pinecone index if needed, removes stale vectors for the same source filename, and upserts vectors in batches.

Inputs:

- `index_name`
- `namespace`
- `vectors`
- `progress_label`
- `log_progress`

Outputs:

- number of vectors upserted

Side effects:

- Creates Pinecone index if missing.
- Deletes old vectors with matching `source_filename`.
- Upserts vectors to Pinecone.
- Logs progress.

Dependencies:

- `get_pinecone_index()`
- `clear_existing_source_vectors()`
- `PINECONE_UPSERT_BATCH_SIZE`

Performance impact:

Medium to high for large documents. Network-bound.

Important detail:

Index dimension is inferred from the first vector:

```text
dimension=len(vectors[0]["values"])
```

Changing embedding models without changing or recreating the Pinecone index can cause dimension mismatch failures.

## `database.query_snippets()`

Purpose:

Queries Pinecone and maps matches into app-level snippet dictionaries.

Inputs:

- `index_name`
- `namespace`
- `question_embedding`
- `top_k`

Outputs:

- `List[dict]` snippets

Side effects:

- Calls Pinecone.

Dependencies:

- `get_pinecone_index()`
- `index.query()`
- `get_match_value()`
- `display_chunk_number()`

Performance impact:

High on the online path when many split questions are asked. It is called once per split question.

Snippet contract:

Each snippet may contain:

- `score`
- `source_filename`
- `chunk_index`
- `chunk_number`
- `chunk_text`
- `page_label`
- `page_start`
- `page_end`
- `heading_name`
- `sub_heading_name`
- `h1`
- `h2`
- `total_chunks`

The rest of the application assumes this shape.

## `app.rerank_snippets()`

Purpose:

Refines Pinecone retrieval results before context construction.

Inputs:

- `snippets`
- `question`
- `top_k`

Outputs:

- top reranked snippets

Side effects:

- None.

Dependencies:

- `tokenize_for_reranking()`
- `normalized_vector_scores()`
- `overlap_score()`
- `snippet_heading_text()`

Performance impact:

Low. It is pure Python over a small candidate set. Its quality impact is higher than its compute cost.

Scoring formula:

```text
rerank_score =
  RERANK_VECTOR_WEIGHT  * normalized_vector_score
  + RERANK_TEXT_WEIGHT  * body_overlap
  + RERANK_HEADING_WEIGHT * heading_overlap
```

Default weights:

```text
RERANK_VECTOR_WEIGHT   = 0.45
RERANK_TEXT_WEIGHT     = 0.35
RERANK_HEADING_WEIGHT  = 0.20
```

## `app.filter_snippets_by_relevance()`

Purpose:

Filters reranked snippets using the raw Pinecone similarity score.

Inputs:

- `snippets`
- `min_score`, default `MIN_RETRIEVAL_SCORE`

Outputs:

- filtered snippets capped to `TOP_K`

Side effects:

- None.

Dependencies:

- `retrieval_score()`

Performance impact:

Low.

Important detail:

The threshold is applied to raw vector similarity, not `rerank_score`. This means reranking can reorder snippets, but it cannot rescue a snippet below the vector threshold.

## `app.build_question_contexts()`

Purpose:

Runs retrieval independently for every split question and packages the result for generation.

Inputs:

- `questions`
- `question_embeddings`
- `retrieve_fn`
- `log`

Outputs:

```text
(question_contexts, deduped_snippets)
```

Side effects:

- Logs per-question retrieval details.
- Calls Pinecone through `retrieve_fn`.

Dependencies:

- `retrieve_fn`
- `filter_snippets_by_relevance()`
- `dedupe_snippets()`

Performance impact:

High when many split questions are present because retrieval is sequential.

Question context shape:

```text
{
  "number": 1,
  "question": "...",
  "snippets": [...]
}
```

## `app.build_question_split_prompt()`

Purpose:

Builds the instruction prompt for converting one user question into self-contained retrieval questions.

Inputs:

- original question string

Outputs:

- prompt string

Side effects:

- None.

Dependencies:

- `MAX_QUESTIONS_PER_ASK`

Architectural impact:

This prompt is crucial for multi-question support. It asks the LLM to resolve pronouns and preserve context so each split question can be retrieved independently.

## `app.parse_question_split_response()`

Purpose:

Parses the LLM response from question splitting.

Inputs:

- response text

Outputs:

- `List[str]`

Side effects:

- None.

Dependencies:

- `json.loads`
- `QUESTION_JSON_ARRAY_RE`

Important behavior:

- Handles plain JSON arrays.
- Handles fenced JSON.
- Attempts to extract the first JSON array from extra text.
- Accepts dict responses with a `questions` key.

## `app.split_user_questions()`

Purpose:

Orchestrates question splitting and fallback behavior.

Inputs:

- `question`
- optional `llm_splitter`

Outputs:

- normalized list of questions

Side effects:

- Calls an LLM splitter.
- Logs fallback warnings.
- Logs split question count/details.

Dependencies:

- `split_user_questions_with_gemini()` by default
- `normalize_split_questions()`
- `clean_question_fragment()`
- `log_split_questions()`

Important behavior:

If the LLM splitter fails or returns unusable output, the original question is used as a single fallback question.

## `app.build_context()`

Purpose:

Converts retrieved snippets into text context for the LLM.

Inputs:

- `snippets`
- `max_chars`

Outputs:

- context string
- or `NO_RELEVANT_CONTEXT_FOUND` when snippets are empty

Side effects:

- None.

Dependencies:

- `source_chunk_label()`
- `truncate_text()`

Performance impact:

Low compute cost, high prompt-size impact.

Context format:

```text
[1] filename | Chunk N of M | Page X | H1 > H2
chunk text...

[2] filename | Chunk N of M | Page Y
chunk text...
```

## `app.build_structured_rag_prompt()`

Purpose:

Builds a single strict prompt for all split questions while keeping each question tied to its own context block.

Inputs:

- `question_contexts`

Outputs:

- prompt string

Side effects:

- None.

Dependencies:

- `build_structured_prompt_with_context_limit()`
- `MAX_CONTEXT_CHARS_PER_QUESTION`
- `MAX_STRUCTURED_PROMPT_CHARS`

Important behavior:

If the prompt exceeds `MAX_STRUCTURED_PROMPT_CHARS`, the function reduces the per-question context limit and rebuilds the prompt.

## `app.answer_all_questions_once()`

Purpose:

Calls Gemini once to answer all split questions from their isolated contexts.

Inputs:

- `question_contexts`

Outputs:

- raw response text

Side effects:

- Calls Gemini generation API.

Dependencies:

- `build_structured_rag_prompt()`
- `GEMINI_API_KEY`
- `GEMINI_GENERATION_MODEL`

Performance impact:

High. This is one of the slowest online steps, but batching all questions into a single generation call avoids one generation call per split question.

## `app_hf.answer_all_questions_once()`

Purpose:

Calls local Qwen once to answer all split questions from their isolated contexts.

Inputs:

- `question_contexts`

Outputs:

- raw response text

Side effects:

- Lazily loads Qwen model if not already loaded.
- Runs local inference.

Dependencies:

- `gemini_app.build_structured_rag_prompt()`
- `run_qwen()`
- Qwen token settings

Performance impact:

High. Local generation is likely the slowest online operation in the HF path, especially on CPU.

Important behavior:

`max_new_tokens` is calculated as:

```text
min(
  QWEN_BATCH_MAX_NEW_TOKENS,
  max(QWEN_MAX_NEW_TOKENS, question_count * QWEN_ANSWER_TOKENS_PER_QUESTION)
)
```

This gives more output budget for multiple questions, capped by `QWEN_BATCH_MAX_NEW_TOKENS`.

## `app_hf.run_qwen()`

Purpose:

Formats chat messages, tokenizes the prompt, runs local generation, and decodes the model output.

Inputs:

- `prompt`
- optional `system_content`
- optional `max_new_tokens`

Outputs:

- generated text string

Side effects:

- Loads model/tokenizer through `get_qwen_model()` if needed.
- Uses local CPU/GPU memory.

Dependencies:

- `torch`
- `transformers`
- `QWEN_MAX_INPUT_TOKENS`
- `QWEN_MAX_NEW_TOKENS`

Performance impact:

Very high on the HF online path.

Potential risk:

The tokenizer uses truncation with `max_length=QWEN_MAX_INPUT_TOKENS`. If the structured prompt is too long, important context or return-format instructions may be truncated. Because truncation is token-based and prompt-size limiting is character-based, the two limits may not align perfectly.

## `app.parse_structured_responses()`

Purpose:

Parses the model response into answers for each split question.

Inputs:

- raw `response_text`
- `question_contexts`

Outputs:

- `List[(question, answer)]`

Side effects:

- None.

Dependencies:

- `STRUCTURED_ANSWER_MARKER_RE`
- `clean_answer()`
- `normalize_not_found_answer()`

Important behavior:

- Looks for `QUESTION N:` markers.
- Falls back to treating the whole response as one answer when there is only one question and no marker.
- Forces `Information not found in the database.` for any question with no snippets.

---

# 6. Data Flow and State Flow

## Upload Data Shape Evolution

```text
Browser file upload
  type: FileStorage
  |
  v
Saved file
  type: pathlib.Path
  example: uploads/<uuid>-policy.pdf
  |
  v
Extracted pages
  type: List[TextPage]
  shape:
    TextPage(page_number: int, text: str)
  |
  v
Text units
  type: List[TextUnit]
  shape:
    TextUnit(text: str, page_number: int, h1: str, h2: str)
  |
  v
Chunks
  type: List[TextChunk]
  shape:
    TextChunk(
      chunk_index,
      text,
      page_start,
      page_end,
      heading_name,
      sub_heading_name,
      h1,
      h2,
    )
  |
  v
Embedding input
  type: List[str]
  value: [chunk.text, ...]
  |
  v
Embeddings
  type: List[List[float]]
  |
  v
Pinecone vectors
  type: List[dict]
  shape:
    {
      "id": "...",
      "values": [...],
      "metadata": {...}
    }
  |
  v
Pinecone namespace
```

## Ask Data Shape Evolution

```text
User question
  type: str
  |
  v
Split questions
  type: List[str]
  |
  v
Question embeddings
  type: List[List[float]]
  |
  v
Pinecone matches
  type: SDK objects or dicts
  |
  v
Snippets
  type: List[dict]
  |
  v
Question contexts
  type: List[dict]
  shape:
    {
      "number": int,
      "question": str,
      "snippets": List[dict]
    }
  |
  v
Structured prompt
  type: str
  |
  v
Raw LLM response
  type: str
  |
  v
Parsed question answers
  type: List[(question, answer)]
  |
  v
Rendered HTML
```

## Metadata Propagation

Metadata is created during vector building and later recovered from Pinecone results.

### Gemini vector metadata

`etl.build_gemini_vectors()` includes:

- `source_filename`
- `document_id`
- `chunk_index`
- `chunk_text`
- `chunk_char_count`
- `page_start`
- `page_end`
- `page_label`
- `heading_name`
- `sub_heading_name`
- `h1`
- `h2`
- `total_chunks`
- `total_pages`
- `extracted_char_count`
- `extraction_source`

### HuggingFace vector metadata

`etl.build_hf_vectors()` includes:

- `source_filename`
- `document_id`
- `chunk_index`
- `chunk_text`
- `page_label`
- `heading_name`
- `sub_heading_name`
- `h1`
- `h2`
- `total_chunks`
- `embedding_model`
- `llm_model`

Notable difference:

The HF metadata currently does not include `page_start`, `page_end`, `chunk_char_count`, `total_pages`, `extracted_char_count`, or `extraction_source`, while the Gemini metadata does. `database.query_snippets()` can handle missing `page_start` and `page_end`, but this reduces available debugging and provenance detail in the HF path.

## Snippet Lifecycle

```text
Pinecone match
  |
  v
database.query_snippets()
  creates snippet dict
  |
  v
app.rerank_snippets()
  copies snippet and adds:
    rerank_score
    original_rank
  |
  v
app.filter_snippets_by_relevance()
  keeps snippets above MIN_RETRIEVAL_SCORE
  |
  v
app.build_context()
  serializes snippets into prompt context
  |
  v
templates/index.html
  displays snippet metadata, score, rerank_score, and chunk text
```

## Embedding Lifecycle

```text
Document chunk text
  -> document embedding
  -> stored in Pinecone

Split user question
  -> query embedding
  -> used for Pinecone search
  -> discarded after request
```

There is no persistent embedding cache outside Pinecone. Query embeddings are computed on every ask request.

## Retrieval Result Lifecycle

```text
database.query_snippets()
  returns candidate_count snippets

app.rerank_snippets()
  returns TOP_K snippets after weighted rerank

app.filter_snippets_by_relevance()
  applies MIN_RETRIEVAL_SCORE

app.build_question_contexts()
  stores filtered snippets under that question
  deduplicates all snippets for frontend display
```

Important detail:

Generation receives per-question snippets. The frontend receives a deduplicated combined list across all split questions.

---

# 7. RAG Pipeline Analysis

## Current RAG Strategy

The application uses a classic retrieve-then-generate RAG strategy:

1. Convert documents into chunks.
2. Embed chunks.
3. Store embeddings and chunk metadata in Pinecone.
4. Convert user questions into embeddings.
5. Retrieve semantically similar chunks.
6. Rerank candidates with simple lexical and heading overlap signals.
7. Build a prompt that includes only retrieved context.
8. Generate answers under strict no-outside-knowledge instructions.

The system is designed to answer from indexed documents only. It should not act as a general HR chatbot.

## Multi-Question Strategy

The application supports compound questions through LLM-based question splitting.

Example:

```text
Original:
For employees on probation, what is the notice period and leave eligibility?

Split:
1. For employees on probation, what is the notice period?
2. For employees on probation, what is the leave eligibility?
```

Each split question gets:

- its own query embedding
- its own Pinecone retrieval
- its own snippet set
- its own context block
- its own parsed answer

This avoids a common RAG failure mode where one broad query retrieves context for only one part of a compound question.

## Retrieval Strategy

Retrieval uses Pinecone vector similarity first, then app-level reranking.

```text
Pinecone candidate retrieval
  candidate count: RERANK_CANDIDATE_COUNT
  |
  v
App reranking
  final count: TOP_K
  |
  v
Raw score threshold
  threshold: MIN_RETRIEVAL_SCORE
```

Strengths:

- Keeps Pinecone query simple.
- Adds lexical precision without needing a second model.
- Heading overlap gives useful boost for policy sections.
- Separate retrieval per split question improves coverage.

Limitations:

- Lexical overlap is bag-of-words only.
- No semantic reranker or cross-encoder.
- No metadata filters for document type, version, source, department, country, or date.
- `MIN_RETRIEVAL_SCORE` is global even though score distributions differ between embedding models.
- Filtering uses raw vector score, not final rerank score.

## Chunking Strategy

Chunks are:

- page-aware
- paragraph/sentence-aware
- heading-aware
- overlapped
- character-size based

Default values:

```text
CHUNK_SIZE     = 500
CHUNK_OVERLAP  = 150
```

The chunker attempts to preserve section boundaries:

```text
if current section changes:
  finalize current chunk
  start new chunk
```

Strengths:

- Page labels are preserved.
- Headings are propagated into metadata.
- Chunks are relatively small, which helps retrieval precision.
- Overlap reduces boundary-loss problems.

Limitations:

- Character count is a rough proxy for model tokens.
- Heading detection is heuristic.
- Tables, lists, and policy numbering may lose structure during normalization.
- Very small chunks may fragment policy clauses and increase retrieval fanout.

## Context Handling

Context is built independently per split question.

```text
QUESTION 1: ...

CONTEXT 1:
[1] source label
chunk text

==================================================

QUESTION 2: ...

CONTEXT 2:
[1] source label
chunk text
```

The prompt instructs the LLM:

- each question is independent
- use only the corresponding context
- never use another question's context
- return the exact not-found response when insufficient
- do not list source names or chunk numbers

The code also enforces a maximum context size:

```text
MAX_CONTEXT_CHARS_PER_QUESTION = 1800
MAX_STRUCTURED_PROMPT_CHARS    = 12000
```

If the full prompt is too large, the per-question context limit is reduced.

## Hallucination Prevention

Current defenses:

- Strict prompt rules.
- Per-question context isolation.
- `NO_RELEVANT_CONTEXT_FOUND` sentinel.
- Exact not-found answer requirement.
- Post-processing to normalize not-found variants.
- Forced not-found output when a question has no snippets.
- Source sections are stripped from model output.

Remaining risks:

- If retrieved snippets are related but insufficient, the model may still infer.
- A local Qwen model may not follow formatting or strict not-found instructions as reliably as a larger model.
- Prompt truncation in `run_qwen()` can remove important rules or contexts.
- The parser depends on `QUESTION N:` markers for multi-question responses.

## Prompt Orchestration

Question splitting prompt:

- asks for a JSON array only
- asks for self-contained retrieval questions
- resolves pronouns
- caps output using `MAX_QUESTIONS_PER_ASK`

Answer prompt:

- embeds all question/context pairs in one prompt
- requires exact response shape:

```text
QUESTION 1: <answer>

QUESTION 2: <answer>
```

This structured prompt enables one generation call for multiple questions. That is a good latency/cost tradeoff, but it makes prompt length management more important.

---

# 8. Performance Analysis

## Likely Slowest Operations

### 1. Local Qwen generation

In the HF path, `app_hf.run_qwen()` is likely the slowest online operation, especially on CPU.

Reasons:

- The model is loaded lazily on first use.
- Generation is autoregressive.
- The app calls Qwen for question splitting and answer generation.
- Prompt size grows with number of split questions and retrieved chunks.

### 2. Google Document AI extraction

In non-RAG-only upload mode, `etl.extract_pages_with_document_ai()` can be slow.

Reasons:

- It sends file content to a remote service.
- OCR/layout processing is heavier than local text extraction.

### 3. Embedding all chunks during ingestion

For Gemini ingestion, `etl.embed_texts()` may call the embedding API once per item when the embedding model name contains `gemini-embedding-2`.

For HF ingestion, `etl.embed_hf_texts()` is local and batched, but CPU embedding large documents can still be slow.

### 4. Sequential per-question retrieval

`build_question_contexts()` loops through split questions sequentially. Each question triggers a Pinecone query. Compound questions can therefore multiply retrieval latency.

### 5. Pinecone client/index overhead

`database.get_pinecone_index()` creates a Pinecone client and lists indexes whenever called. Query and upsert paths do not cache the index object.

## Redundant Operations

Potentially redundant or repeated work:

- Query embeddings are recomputed for repeated identical questions.
- Question splitting is repeated for repeated identical questions.
- Retrieval is repeated for repeated identical split questions.
- `get_pinecone_index()` repeats client and index lookup work.
- Qwen is called twice per ask request in the HF path: splitting and answering.
- Uploaded files remain in `uploads/` after indexing, even though Pinecone stores the chunks.

## Unnecessary LLM Calls

Question splitting is useful for compound questions, but it may be unnecessary for simple single questions.

Possible optimization:

- Use a cheap deterministic pre-check for obvious single questions.
- Only call the splitter when the input appears compound.

Tradeoff:

- Rule-based detection can miss compound queries.
- LLM splitting improves retrieval quality for ambiguous multi-part asks.

## Sequential Execution Problems

Sequential path in `build_question_contexts()`:

```text
for each split question:
  retrieve from Pinecone
  rerank
  filter
```

This could be parallelized because each split question is independent.

Sequential path in Gemini embedding:

When `GEMINI_EMBEDDING_MODEL` contains `gemini-embedding-2`, `embed_texts()` embeds one item at a time.

## Context Inflation Issues

Context grows with:

- number of split questions
- `TOP_K`
- chunk length
- source labels
- page/heading labels

The system uses character limits, but language models operate on tokens. This can cause:

- prompts that are shorter than needed
- prompts that still exceed token budget
- Qwen truncating important parts

## Estimated Runtime Cost by Request Type

### Upload, RAG-only PDF with HF embeddings

Likely order from slowest to fastest:

1. HF embedding of all chunks.
2. Pinecone upsert.
3. PDF parsing.
4. Chunking.

### Upload, Document AI extraction

Likely order from slowest to fastest:

1. Document AI extraction.
2. Embedding all chunks.
3. Pinecone upsert.
4. Chunking.

### Ask, HF/Qwen path

Likely order from slowest to fastest:

1. Qwen answer generation.
2. Qwen question splitting.
3. Query embedding.
4. Pinecone retrieval per split question.
5. Reranking/context assembly.

### Ask, Gemini path

Likely order from slowest to fastest:

1. Gemini answer generation.
2. Gemini question splitting.
3. Gemini query embeddings.
4. Pinecone retrieval per split question.
5. Reranking/context assembly.

Actual order depends on network, model size, hardware, document size, and number of split questions.

---

# 9. Suggested Improvements

## Batching

Recommended:

- Batch supported embedding calls where the provider allows it.
- Keep HF embedding batching, but tune `EMBEDDING_BATCH_SIZE` based on CPU/GPU memory.
- Consider batch querying Pinecone if the SDK and index support multi-query patterns, or parallelize per-question queries.

Impact:

- Faster ingestion.
- Faster multi-question ask requests.

## Caching

Recommended caches:

- Query split cache: original question -> split questions.
- Query embedding cache: split question -> embedding.
- Retrieval cache: embedding/question hash -> top snippets.
- Pinecone index client cache.
- Prompt/answer cache for repeated exact queries if acceptable.

Impact:

- Faster repeated development/debugging.
- Lower API usage.
- Reduced Pinecone overhead.

## Async Processing

Recommended:

- Move upload indexing to a background job.
- Return an indexing status page or job id.
- Avoid blocking Flask worker while OCR/embedding/upsert runs.

Possible tools:

- Celery
- RQ
- Dramatiq
- a simple background worker for the POC

Impact:

- Better user experience for large uploads.
- Better server responsiveness.

## Prompt Optimization

Recommended:

- Convert character limits to token-aware limits.
- Put return-format instructions after context for Qwen if truncation risks removing the tail.
- Consider shorter source labels in model context while keeping full labels for frontend.
- Add a small self-check instruction: answer only if an exact supporting statement is present.
- Use a no-answer classifier or sufficiency check for sensitive policy answers.

Impact:

- Reduced prompt size.
- Lower truncation risk.
- Better compliance with not-found behavior.

## Retrieval Optimization

Recommended:

- Tune `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, and `RERANK_CANDIDATE_COUNT` on representative HR documents.
- Add metadata filters such as policy type, geography, department, version, or active date.
- Use hybrid retrieval if Pinecone setup supports sparse/dense retrieval.
- Consider MMR to reduce duplicate chunks.
- Consider storing parent document/section ids for parent-child retrieval.

Impact:

- Better answer relevance.
- Less duplicate context.
- Better support for multiple policy documents.

## Reranking

Current reranking is lightweight and cheap. For better quality:

- Add a cross-encoder reranker.
- Add a local reranker model such as a bge-reranker variant.
- Add title/heading boosts based on structured section metadata.
- Use rerank score for filtering, or combine raw and rerank thresholds.

Impact:

- Better precision.
- Less hallucination from weakly related snippets.

Tradeoff:

- Higher latency unless reranking is optimized or batched.

## Model Serving Improvements

For local Qwen:

- Serve the model through a dedicated inference server.
- Consider quantization for CPU or memory-constrained environments.
- Consider GPU deployment with a model server.
- Consider vLLM, Text Generation Inference, llama.cpp-compatible flows, or an OpenAI-compatible local server depending on model format.
- Warm the model at startup if predictable latency matters more than startup time.

Impact:

- Lower first-request latency.
- Cleaner separation between web app and model runtime.
- Better concurrency controls.

## Local Vector DB Alternatives

For a local/offline POC:

- FAISS
- Chroma
- Qdrant local
- LanceDB

Pinecone remains useful for managed scalable vector search. A local vector DB may be simpler for offline development and testing.

## Streaming

Recommended:

- Stream generated answers to the browser for long Qwen responses.
- Keep retrieval complete before generation, then stream only the generation phase.

Impact:

- Better perceived latency.
- Useful for slower local models.

## Token Optimization

Recommended:

- Replace character-based prompt caps with tokenizer-aware budgeting.
- Deduplicate overlapping snippets before prompt construction per question.
- Compress context labels.
- Use section summaries for long documents.
- Reduce `TOP_K` when reranked scores drop sharply.

Impact:

- Lower latency.
- Less prompt truncation.
- Better model focus.

---

# 10. Dependency Graph

## Module Dependency Graph

```text
templates/index.html
        ^
        |
app.py  --------------------------+
  |                               |
  | imports                       |
  v                               |
etl.py ---------------> database.py
  |                       |
  |                       v
  |                    Pinecone
  |
  +-- Google Document AI
  +-- Google Gemini embeddings
  +-- SentenceTransformer

app_hf.py
  |
  +-- imports app.py as gemini_app
  +-- imports etl.py
  +-- imports database.py
  +-- uses transformers/torch
  +-- renders templates/index.html
```

## Upload Critical Path: Gemini

```text
app.upload_document()
  -> etl.detect_mime_type()
  -> uploaded_file.save(saved_path)
  -> etl.index_gemini_document()
     -> etl._extract_document()
        -> etl.extract_pages_for_indexing()
           -> etl.extract_pdf_pages()
           OR etl.extract_pages_with_document_ai()
     -> etl._chunk_document()
        -> etl.split_pages_into_chunks()
     -> etl.embed_texts()
     -> etl.build_gemini_vectors()
     -> database.upsert_vectors()
        -> database.get_pinecone_index(create=True)
        -> database.clear_existing_source_vectors()
        -> index.upsert()
```

## Upload Critical Path: HF/Qwen

```text
app_hf.upload_document()
  -> etl.detect_mime_type()
  -> uploaded_file.save(saved_path)
  -> etl.index_hf_document()
     -> etl._extract_document()
     -> etl._chunk_document()
     -> etl.embed_hf_texts()
        -> etl.get_sentence_transformer()
        -> model.encode()
     -> etl.build_hf_vectors()
     -> database.upsert_vectors()
        -> database.get_pinecone_index(create=True)
        -> database.clear_existing_source_vectors()
        -> index.upsert()
```

## Ask Critical Path: Gemini

```text
app.ask_question()
  -> app.split_user_questions()
     -> app.split_user_questions_with_gemini()
        -> app.build_question_split_prompt()
        -> Gemini generate_content()
        -> app.parse_question_split_response()
  -> etl.embed_texts(task_type="RETRIEVAL_QUERY")
  -> app.build_question_contexts()
     -> app.retrieve_relevant_chunks()
        -> database.retrieve_relevant_chunks()
           -> database.query_snippets()
        -> app.rerank_snippets()
     -> app.filter_snippets_by_relevance()
     -> app.dedupe_snippets()
  -> app.answer_all_questions_once()
     -> app.build_structured_rag_prompt()
     -> Gemini generate_content()
  -> app.parse_structured_responses()
  -> app.format_multi_question_answer()
  -> render_template()
```

## Ask Critical Path: HF/Qwen

```text
app_hf.ask_question()
  -> app.split_user_questions(llm_splitter=app_hf.split_user_questions_with_qwen)
     -> app_hf.run_qwen()
        -> app_hf.get_qwen_model()
        -> model.generate()
     -> app.parse_question_split_response()
  -> etl.embed_hf_texts()
  -> app.build_question_contexts(retrieve_fn=app_hf.retrieve_relevant_chunks)
     -> app_hf.retrieve_relevant_chunks()
        -> database.retrieve_hf_relevant_chunks()
           -> database.query_snippets()
        -> app.rerank_snippets()
     -> app.filter_snippets_by_relevance()
     -> app.dedupe_snippets()
  -> app_hf.answer_all_questions_once()
     -> app.build_structured_rag_prompt()
     -> app_hf.run_qwen()
        -> model.generate()
  -> app.parse_structured_responses()
  -> app.format_multi_question_answer()
  -> render_template()
```

## Function Dependency Clusters

### Question splitting cluster

```text
split_user_questions()
  -> split_user_questions_with_gemini()
  OR split_user_questions_with_qwen()
  -> build_question_split_prompt()
  -> parse_question_split_response()
  -> normalize_split_questions()
  -> clean_question_fragment()
```

### Retrieval cluster

```text
build_question_contexts()
  -> retrieve_relevant_chunks()
     -> database.retrieve_relevant_chunks()
     OR database.retrieve_hf_relevant_chunks()
     -> database.query_snippets()
  -> rerank_snippets()
     -> tokenize_for_reranking()
     -> normalized_vector_scores()
     -> overlap_score()
     -> snippet_heading_text()
  -> filter_snippets_by_relevance()
  -> dedupe_snippets()
```

### Prompt/generation cluster

```text
answer_all_questions_once()
  -> build_structured_rag_prompt()
     -> build_structured_prompt_with_context_limit()
        -> build_context()
           -> source_chunk_label()
           -> truncate_text()
  -> LLM call
  -> parse_structured_responses()
     -> clean_answer()
        -> strip_source_section()
     -> normalize_not_found_answer()
```

### Ingestion cluster

```text
index_gemini_document() / index_hf_document()
  -> _extract_document()
     -> extract_pages_for_indexing()
        -> extract_pdf_pages()
        OR extract_pages_with_document_ai()
  -> _chunk_document()
     -> split_pages_into_chunks()
        -> split_page_text_into_units()
           -> classify_heading_line()
           -> split_long_text()
  -> embed_texts() or embed_hf_texts()
  -> build_gemini_vectors() or build_hf_vectors()
  -> database.upsert_vectors()
```

---

# 11. Production Readiness Review

## Scalability

Current state:

- Suitable for a POC or small internal demo.
- Online ask requests are synchronous.
- Upload indexing is synchronous.
- Pinecone can scale vector search, but the Flask app does not currently isolate long-running work.
- Local Qwen model inference inside Flask can limit concurrency.

Risks:

- Large uploads can block a Flask worker.
- Slow local generation can block a Flask worker.
- Multiple WSGI processes can each load their own Qwen model, increasing memory use.
- No request queue or backpressure exists.

Recommended production direction:

- Background jobs for ingestion.
- Dedicated model-serving process.
- Cached Pinecone index clients.
- Request timeouts and concurrency limits.

## Maintainability

Strengths:

- The codebase is small and readable.
- ETL and Pinecone code are mostly separated from Flask routes.
- Dataclasses clarify text extraction and chunking shapes.
- The same RAG orchestration functions are reused by both model paths.

Weaknesses:

- `app.py` mixes Flask routes and reusable RAG services.
- `app_hf.py` imports `app.py`, which creates tight coupling between two apps.
- Config is spread across modules as top-level constants.
- There are no tests in the repo.
- Requirements are unpinned.

## Modularity

Current module boundaries:

```text
app.py       route handlers + shared RAG orchestration
app_hf.py    HF/Qwen route handlers + Qwen adapter
etl.py       extraction/chunking/embedding/indexing
database.py  Pinecone adapter
template     server-rendered UI
```

This is good enough for a POC. For production, the main issue is that RAG orchestration is not isolated from Flask app startup.

## Observability

Strengths:

- Logging is already present.
- `LOG_LEVEL` and `AGENT_LOG_LEVEL` are configurable.
- Request timing is logged for splitting, embedding, retrieval, generation, and total request.
- Embedding/upsert progress logs are available.
- Retrieval logs include top score, threshold, and kept counts.

Gaps:

- No request id correlation.
- No structured JSON logs.
- No metrics counters or histograms.
- No tracing across extraction, embedding, Pinecone, and LLM calls.
- No user-visible indexing progress beyond final flash message.

## Logging Quality

Good:

- Timing logs in ask routes.
- Progress logs for embedding and upsert.
- Exceptions are logged with stack traces in route handlers.

Could improve:

- Log model names and index names at app startup.
- Log vector dimensions during indexing.
- Log prompt character/token size and truncation events.
- Log split questions only at appropriate level if questions may be sensitive.
- Add a request id to connect logs for one ask/upload.

## Separation of Concerns

Current separation:

- `database.py` cleanly owns Pinecone operations.
- `etl.py` cleanly owns ingestion and chunking.
- `app.py` owns too much: routes, Gemini calls, shared RAG logic, prompt building, parsing, reranking.
- `app_hf.py` owns routes and local model adapter but relies heavily on `app.py`.

Recommended:

- Move shared RAG logic into a separate module such as `rag.py`.
- Move prompt builders/parsers into `prompts.py`.
- Move model-specific generation into adapter classes.
- Move config into a single `config.py`.

## Extensibility

The current design can be extended, but safe extension requires preserving contracts:

- Snippet dictionary contract from `database.query_snippets()`.
- `question_contexts` contract used by prompt building.
- `QUESTION N:` response format expected by `parse_structured_responses()`.
- Embedding dimension compatibility with Pinecone indexes.
- Template variables expected by `index.html`.

The biggest extensibility risk is hidden coupling between `app_hf.py` and `app.py`.

---

# 12. Suggested Refactor Opportunities

## 1. Extract Shared RAG Orchestration

Create a module such as `rag.py`:

```text
rag.py
  split_user_questions()
  build_question_contexts()
  rerank_snippets()
  build_context()
  build_structured_rag_prompt()
  parse_structured_responses()
```

Benefit:

- `app.py` becomes a route layer.
- `app_hf.py` no longer imports another Flask app as a utility module.
- Tests can target RAG logic without Flask side effects.

## 2. Extract Prompt Logic

Create a module such as `prompts.py`:

```text
prompts.py
  build_question_split_prompt()
  parse_question_split_response()
  build_structured_rag_prompt()
  parse_structured_responses()
```

Benefit:

- Easier prompt iteration.
- Easier parser testing.
- Clearer ownership of prompt/response contracts.

## 3. Add Model Adapter Interfaces

Create explicit generation and embedding adapters:

```text
EmbeddingProvider
  embed_documents(texts)
  embed_queries(texts)

GenerationProvider
  split_questions(question)
  answer(question_contexts)
```

Possible implementations:

- `GeminiEmbeddingProvider`
- `HuggingFaceEmbeddingProvider`
- `GeminiGenerationProvider`
- `QwenGenerationProvider`

Benefit:

- Cleaner provider switching.
- Easier tests with fake providers.
- Less route-level branching.

## 4. Add a Config Object

Create `config.py` with a typed settings object.

Benefits:

- Centralized environment parsing.
- Easier validation at startup.
- Less repeated `os.getenv()` logic.

## 5. Add a Retrieval Service

Create `retrieval.py`:

```text
RetrievalService
  retrieve(question, embedding)
  rerank(snippets, question)
  filter(snippets)
```

Benefit:

- Encapsulates Pinecone plus app-level reranking.
- Easier future changes such as hybrid retrieval, metadata filters, or cross-encoder reranking.

## 6. Add an Ingestion Job Layer

Move upload processing out of request handlers:

```text
POST /upload
  -> save file
  -> enqueue indexing job
  -> redirect to status page
```

Benefit:

- Large documents do not block web requests.
- Easier retry and failure handling.

## 7. Add Tests Around Contracts

High-value tests:

- `parse_question_split_response()`
- `normalize_split_questions()`
- `split_pages_into_chunks()`
- `rerank_snippets()`
- `build_structured_rag_prompt()`
- `parse_structured_responses()`
- `database.query_snippets()` with fake Pinecone result shapes
- route smoke tests for `/`, `/hf`, `/ask`, `/hf/ask` with mocked providers

Benefit:

- Protects against regressions in prompt parsing and retrieval contracts.

## 8. Normalize Metadata Across Gemini and HF Paths

Add the same provenance fields to `build_hf_vectors()` that exist in `build_gemini_vectors()`:

- `page_start`
- `page_end`
- `chunk_char_count`
- `total_pages`
- `extracted_char_count`
- `extraction_source`

Benefit:

- Better debugging.
- Consistent frontend/source behavior.
- More flexible future filtering.

---

# 13. Simplified Beginner-Friendly Overview

This application lets someone upload an HR policy document and ask questions about it.

The app does not simply send the whole document to the model. Instead, it prepares the document first.

```text
Step 1: Upload a document.
Step 2: Extract text from the document.
Step 3: Break the text into small chunks.
Step 4: Turn each chunk into a numeric vector called an embedding.
Step 5: Store those vectors in Pinecone.
```

Later, when someone asks a question:

```text
Step 1: Split the question if it asks multiple things.
Step 2: Turn each smaller question into an embedding.
Step 3: Search Pinecone for chunks with similar embeddings.
Step 4: Put the best chunks into a prompt.
Step 5: Ask the language model to answer using only those chunks.
Step 6: Show the answer and the chunks that were retrieved.
```

The main idea is:

```text
Pinecone finds relevant document text.
The LLM writes the answer from that text.
```

In the HuggingFace version:

- embeddings come from `sentence-transformers`
- answers come from local Qwen2.5
- vectors are stored in the HF Pinecone index

The most important files are:

- `app_hf.py`: web routes for the local Qwen/HuggingFace version
- `app.py`: web routes for the Gemini version and shared RAG helpers
- `etl.py`: document extraction, chunking, embeddings, indexing
- `database.py`: Pinecone operations
- `templates/index.html`: the web page

If you want to change how documents are split, start in `etl.py`.

If you want to change how chunks are retrieved or reranked, start in `app.py` and `database.py`.

If you want to change how Qwen answers, start in `app_hf.py`.

If you want to change the UI, start in `templates/index.html`.

---

# 14. Advanced Engineering Overview

The system is a synchronous Flask RAG application with dual provider implementations. The Gemini implementation is the original path, while the HF/Qwen implementation reuses the Gemini path's orchestration and prompt contracts.

The core abstraction, although not explicitly named, is:

```text
Question -> QuestionContexts -> StructuredPrompt -> StructuredAnswers
```

The same context and parsing contract is shared across Gemini and Qwen. That is the most important internal design decision.

## Provider Split

```text
Gemini provider stack:
  generation: google-genai
  embeddings: google-genai
  vector index: PINECONE_INDEX_NAME

HF/Qwen provider stack:
  generation: transformers + torch + Qwen2.5
  embeddings: sentence-transformers
  vector index: HF_PINECONE_INDEX_NAME
```

The two stacks share:

- extraction
- chunking
- vector metadata shape, partly
- Pinecone upsert/query adapter
- reranking
- context assembly
- answer prompt format
- answer parser
- frontend template

## Retrieval Contract

`database.query_snippets()` is the boundary between vector storage and RAG orchestration. Anything behind this function can change if it still returns the expected snippet dictionary.

Current retrieval quality comes from three layers:

1. embedding similarity in Pinecone
2. lexical/heading rerank in `rerank_snippets()`
3. score threshold in `filter_snippets_by_relevance()`

The threshold is a high-leverage tuning parameter because it controls whether the model sees context or gets forced into not-found behavior.

## Prompt Contract

The answer-generation prompt requires the LLM to emit:

```text
QUESTION 1: <answer>
QUESTION 2: <answer>
```

`parse_structured_responses()` depends on that format. If the prompt changes, parser behavior must be tested.

For Qwen, strict output formatting may be less reliable than for a stronger hosted model. If multi-question responses parse poorly, the likely fix is either prompt tuning or a more robust parser.

## Index Compatibility

Embedding model changes are index-level changes. Pinecone index dimension is fixed at creation time. If `SENTENCE_TRANSFORMER_MODEL` changes to a model with a different vector dimension, the HF index must be recreated or a new index name must be used.

The current default separation between Gemini and HF indexes is correct and should be preserved.

## Synchronous Runtime Model

The current runtime is simple:

```text
one HTTP request
  does all work synchronously
  returns final rendered HTML
```

This is easy to reason about, but weak for production-scale ingestion and slow local generation.

Production direction:

- route layer
- job layer for ingestion
- retrieval service
- generation service
- model server
- observability layer

---

# 15. How To Debug This System

## Start With Which App Path You Are Using

Check the URL:

```text
/ask       -> Gemini path in app.py
/hf/ask    -> HuggingFace/Qwen path in app_hf.py

/upload    -> Gemini indexing
/hf/upload -> HF indexing
```

This matters because each path uses a different embedding model and Pinecone index.

## Debug Upload Failures

Follow this order:

1. Check file type.

   `etl.detect_mime_type()` only looks at the file extension. Supported extensions are:

   ```text
   pdf
   png
   jpg
   jpeg
   ```

2. Check `RAG_ONLY`.

   If `RAG_ONLY=True`, only PDFs are accepted, and they must have embedded/selectable text.

3. Check extraction.

   RAG-only path:

   ```text
   etl.extract_pdf_pages()
   ```

   OCR path:

   ```text
   etl.extract_pages_with_document_ai()
   ```

4. Check whether pages contain text.

   Empty extraction raises `EmptyDocumentTextError`.

5. Check chunking.

   No chunks raises `NoDocumentChunksError`.

6. Check embedding.

   Gemini path needs `GEMINI_API_KEY`.

   HF path needs local `sentence-transformers` dependencies and model availability.

7. Check Pinecone.

   Pinecone needs `PINECONE_API_KEY`.

   A dimension mismatch usually means the embedding model changed but the index did not.

## Debug Ask Failures

Follow this order:

1. Confirm the question is not empty.
2. Check question splitting logs.
3. Check query embedding.
4. Check Pinecone index and namespace.
5. Check retrieved snippet count.
6. Check top retrieval score vs `MIN_RETRIEVAL_SCORE`.
7. Check generated prompt size.
8. Check raw LLM output if parsing fails.

Important logs:

```text
Question splitting completed in ...
Question embeddings completed in ...
Question retrieval completed in ...
Batched answer generation completed in ...
Total question request completed in ...
```

HF logs are prefixed with `HF`.

## Debug Poor Answers

Look at the retrieved chunks shown in the UI.

If chunks are irrelevant:

- lower or tune `MIN_RETRIEVAL_SCORE`
- increase `RERANK_CANDIDATE_COUNT`
- tune `TOP_K`
- inspect chunking quality
- inspect heading detection
- reindex after changing chunk settings

If chunks are relevant but answer is wrong:

- inspect the structured prompt
- check if Qwen/Gemini followed the prompt format
- increase answer token budget for Qwen
- reduce context noise
- improve prompt wording

If answer says not found but source exists:

- the relevant chunk may not be retrieved
- the vector score may be below threshold
- the question splitter may have changed the meaning
- the chunk might be too small or missing surrounding context

## Debug Qwen-Specific Issues

Symptoms:

- first HF ask is very slow
- process memory jumps
- answers are cut off
- model ignores `QUESTION N:` format

Likely causes:

- model loading happens on first request
- CPU inference is slow
- `QWEN_MAX_NEW_TOKENS` or `QWEN_BATCH_MAX_NEW_TOKENS` is too low
- prompt exceeds `QWEN_MAX_INPUT_TOKENS` and gets truncated

Useful settings:

```text
QWEN_LLM_MODEL
QWEN_MAX_INPUT_TOKENS
QWEN_MAX_NEW_TOKENS
QWEN_ANSWER_TOKENS_PER_QUESTION
QWEN_BATCH_MAX_NEW_TOKENS
QWEN_DEVICE
```

## Debug Pinecone Issues

Check:

- `PINECONE_API_KEY`
- `PINECONE_INDEX_NAME`
- `PINECONE_NAMESPACE`
- `HF_PINECONE_INDEX_NAME`
- `HF_PINECONE_NAMESPACE`
- embedding vector dimension
- whether the index exists
- whether the namespace has vectors

Remember:

```text
Gemini queries must use the Gemini index.
HF queries must use the HF index.
```

Crossing those paths can fail by dimension mismatch or silently produce poor retrieval.

## Debug Chunking

Chunking logic lives in:

```text
etl.split_pages_into_chunks()
etl.split_page_text_into_units()
etl.classify_heading_line()
```

If retrieval misses content:

- inspect extracted text before chunking
- inspect generated chunks
- check if headings are being misclassified
- increase `CHUNK_SIZE`
- reduce or increase `CHUNK_OVERLAP`
- check whether a policy clause is split across chunks

## Debug Parser Issues

Question split parser:

```text
app.parse_question_split_response()
```

Answer parser:

```text
app.parse_structured_responses()
```

If answer parsing fails for multiple questions, inspect whether the model emitted exact markers:

```text
QUESTION 1:
QUESTION 2:
```

---

# 16. How To Extend This System Safely

## Add a New Embedding Model

Safe path:

1. Add a new environment variable or provider.
2. Use a new Pinecone index name.
3. Reindex documents.
4. Verify query embeddings use the same model as document embeddings.
5. Check vector dimension before upsert.

Do not point a new embedding model at an old Pinecone index unless the dimension and retrieval behavior are intentionally compatible.

## Add a New LLM

Safe path:

1. Implement a function that can split questions or reuse the existing splitter.
2. Implement an answer function that accepts `question_contexts`.
3. Reuse `build_structured_rag_prompt()` if the model can follow the existing format.
4. Reuse or adapt `parse_structured_responses()`.
5. Add route wiring only after the provider works in isolation.

Preserve this output format unless you also update the parser:

```text
QUESTION 1: <answer>
QUESTION 2: <answer>
```

## Add Metadata Filters

Safe path:

1. Add fields in `build_gemini_vectors()` and `build_hf_vectors()`.
2. Confirm Pinecone metadata supports the field types.
3. Update `database.query_snippets()` to accept optional filters.
4. Update route/form logic only after retrieval works.
5. Update the template if the metadata should be visible.

Examples:

- department
- region
- policy version
- effective date
- source type

## Change Chunking

Safe path:

1. Modify `etl.split_pages_into_chunks()` or helpers.
2. Run local checks on representative policy text.
3. Reindex documents.
4. Compare retrieved chunks for known test questions.
5. Tune `TOP_K`, `RERANK_CANDIDATE_COUNT`, and context limits.

Important:

Changing chunking only affects newly indexed documents. Existing Pinecone vectors keep old chunk text and metadata until reindexed.

## Change Retrieval/Reranking

Safe path:

1. Keep the snippet dictionary contract stable.
2. Change `retrieve_relevant_chunks()` or `rerank_snippets()`.
3. Preserve `score` for template display and filtering.
4. Add new fields such as `rerank_score` without removing existing fields.
5. Test with multi-question queries.

## Change Prompting

Safe path:

1. Update prompt builder.
2. Update parser if output format changes.
3. Test one-question and multi-question responses.
4. Test no-context behavior.
5. Test source-section stripping.

Prompt changes are high-impact because they affect hallucination behavior, parser behavior, and answer formatting.

## Add Streaming

Safe path:

1. Keep retrieval synchronous.
2. Stream only generation tokens.
3. Add a streaming endpoint separate from current form POST.
4. Preserve a non-streaming path for debugging.

## Add Authentication

Safe path:

1. Add login/session middleware around upload and ask routes.
2. Replace default `FLASK_SECRET_KEY`.
3. Add CSRF protection for forms.
4. Add upload size limits.
5. Consider per-user namespaces or metadata filters if documents are user-specific.

## Add Tests Before Larger Refactors

Minimum recommended tests:

```text
parse_question_split_response()
split_user_questions() fallback behavior
split_pages_into_chunks()
rerank_snippets()
filter_snippets_by_relevance()
build_structured_rag_prompt()
parse_structured_responses()
database.query_snippets() with fake result objects
```

These tests protect the core contracts while allowing the module structure to improve.

---

# 17. Current Configuration Surface

## Flask and Logging

```text
FLASK_SECRET_KEY
LOG_LEVEL
AGENT_LOG_LEVEL
RAG_ONLY
```

## Gemini

```text
GEMINI_API_KEY
GEMINI_GENERATION_MODEL
GEMINI_EMBEDDING_MODEL
```

## Google Document AI

```text
GOOGLE_CLOUD_PROJECT_ID
GOOGLE_DOCUMENTAI_LOCATION
GOOGLE_DOCUMENTAI_PROCESSOR_ID
GOOGLE_APPLICATION_CREDENTIALS
```

## HuggingFace / Qwen

```text
SENTENCE_TRANSFORMER_MODEL
QWEN_LLM_MODEL
QWEN_MAX_INPUT_TOKENS
QWEN_MAX_NEW_TOKENS
QWEN_ANSWER_TOKENS_PER_QUESTION
QWEN_BATCH_MAX_NEW_TOKENS
QWEN_DEVICE
```

## Chunking and Embedding

```text
CHUNK_SIZE
CHUNK_OVERLAP
EMBEDDING_BATCH_SIZE
```

## Retrieval and Prompting

```text
TOP_K
MAX_QUESTIONS_PER_ASK
RERANK_CANDIDATE_COUNT
RERANK_VECTOR_WEIGHT
RERANK_TEXT_WEIGHT
RERANK_HEADING_WEIGHT
MIN_RETRIEVAL_SCORE
MAX_CONTEXT_CHARS_PER_QUESTION
MAX_STRUCTURED_PROMPT_CHARS
```

## Pinecone

```text
PINECONE_API_KEY
PINECONE_INDEX_NAME
PINECONE_NAMESPACE
HF_PINECONE_INDEX_NAME
HF_PINECONE_NAMESPACE
PINECONE_UPSERT_BATCH_SIZE
```

---

# 18. Practical Modification Map

Use this map when deciding where to make changes.

```text
Change upload validation
  -> app.upload_document()
  -> app_hf.upload_document()
  -> etl.detect_mime_type()

Change PDF/image text extraction
  -> etl.extract_pages_for_indexing()
  -> etl.extract_pdf_pages()
  -> etl.extract_pages_with_document_ai()

Change chunk size or overlap
  -> environment variables CHUNK_SIZE, CHUNK_OVERLAP
  -> etl.split_pages_into_chunks()

Change heading detection
  -> etl.classify_heading_line()

Change document vector metadata
  -> etl.build_gemini_vectors()
  -> etl.build_hf_vectors()
  -> database.query_snippets()
  -> templates/index.html

Change Pinecone index/namespace behavior
  -> database.py

Change retrieval count
  -> TOP_K
  -> RERANK_CANDIDATE_COUNT

Change reranking logic
  -> app.rerank_snippets()

Change retrieval threshold
  -> MIN_RETRIEVAL_SCORE
  -> app.filter_snippets_by_relevance()

Change question splitting
  -> app.build_question_split_prompt()
  -> app.split_user_questions_with_gemini()
  -> app_hf.split_user_questions_with_qwen()
  -> app.parse_question_split_response()

Change answer prompt
  -> app.build_structured_prompt_with_context_limit()
  -> app.build_structured_rag_prompt()

Change answer parsing
  -> app.parse_structured_responses()
  -> app.clean_answer()
  -> app.normalize_not_found_answer()

Change Gemini generation
  -> app.answer_all_questions_once()

Change Qwen generation
  -> app_hf.get_qwen_model()
  -> app_hf.run_qwen()
  -> app_hf.answer_all_questions_once()

Change UI
  -> templates/index.html
```

---

# 19. Key Architectural Decisions

## Decision: Separate Pinecone Indexes for Gemini and HF Embeddings

Why it matters:

Different embedding models can produce different vector dimensions and different semantic spaces. Keeping separate indexes avoids incompatible vectors.

Current implementation:

```text
Gemini: PINECONE_INDEX_NAME
HF:     HF_PINECONE_INDEX_NAME
```

## Decision: LLM-Based Question Splitting

Why it matters:

Multi-part user questions are common. Splitting improves retrieval coverage.

Tradeoff:

Adds an LLM call before retrieval.

## Decision: One Batched Answer Generation Call

Why it matters:

The app retrieves context independently but generates all answers in one call.

Benefit:

Avoids one generation call per split question.

Risk:

The prompt can become large and the model must follow structured output rules.

## Decision: Store Chunk Text in Pinecone Metadata

Why it matters:

The app can retrieve complete context directly from Pinecone without a separate document store.

Benefit:

Simple architecture.

Risk:

Metadata size can become limiting if chunks grow or richer text is stored.

## Decision: Delete Vectors by `source_filename` Before Reindexing

Why it matters:

Re-uploading the same original filename replaces old chunks.

Benefit:

Avoids stale duplicate chunks.

Risk:

No version history for documents with the same filename.

## Decision: Server-Rendered UI

Why it matters:

The app is simple and easy to run.

Benefit:

No frontend build process.

Risk:

No streaming, limited interactivity, synchronous user experience.

---

# 20. Main Risks and Limitations

1. `app.py` is both an app and shared library.

   This makes `app_hf.py` dependent on a module with Flask app side effects.

2. Upload and ask flows are synchronous.

   Large documents and slow local generation can block requests.

3. No tests are present.

   Prompt parsers, chunking, and retrieval contracts can regress silently.

4. Requirements are unpinned.

   Dependency updates can break APIs or behavior.

5. Qwen prompt truncation is possible.

   Character-level prompt budgeting may not prevent token-level truncation.

6. Retrieval threshold is global.

   Different embedding models and documents may need different thresholds.

7. No authentication or authorization.

   This is not production-safe for sensitive HR documents.

8. No persistent document metadata store.

   Pinecone metadata is the only indexed storage for chunk content and provenance.

9. No cleanup of uploaded files.

   Files accumulate in `uploads/`.

10. No explicit upload size limits.

   Large files can stress memory, OCR, embedding, and request timeouts.

---

# 21. Summary

This application is a compact but complete RAG proof of concept. Its core flow is sound:

```text
extract -> chunk -> embed -> store -> retrieve -> prompt -> generate
```

The strongest architectural choices are:

- separate embedding/index paths for Gemini and HF
- page-aware chunk metadata
- multi-question splitting
- per-question retrieval
- single batched generation call
- strict not-found prompt behavior
- visible retrieved snippets for debugging

The highest-impact improvements are:

- extract shared RAG logic out of `app.py`
- add tests for parsers, chunking, reranking, and prompt contracts
- add background indexing
- cache Pinecone clients and query work
- add token-aware context budgeting
- improve local model serving for Qwen
- normalize metadata across Gemini and HF vector builders
- add production controls such as auth, upload limits, and observability

For a new developer joining the project, the fastest way to understand the system is to trace these two paths:

```text
Upload:
  app_hf.upload_document()
    -> etl.index_hf_document()
    -> database.upsert_vectors()

Ask:
  app_hf.ask_question()
    -> question splitting
    -> etl.embed_hf_texts()
    -> database.retrieve_hf_relevant_chunks()
    -> gemini_app.build_structured_rag_prompt()
    -> app_hf.run_qwen()
```

Those paths contain the main architecture, the most important dependencies, and the safest extension points.
