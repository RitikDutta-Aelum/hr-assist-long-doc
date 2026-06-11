import logging
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

import database


load_dotenv()
logger = logging.getLogger(__name__)

MIME_TYPES = {
    "pdf": "application/pdf",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
}

GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
SENTENCE_TRANSFORMER_MODEL = os.getenv(
    "SENTENCE_TRANSFORMER_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "20"))

WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
PARAGRAPH_BREAK_RE = re.compile(r"\n\s*\n+")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)(?:[.)])?\s+\S")
NAMED_HEADING_RE = re.compile(r"^(chapter|section|article|part)\s+\d+\b", re.IGNORECASE)

_sentence_transformer = None


@dataclass(frozen=True)
class TextPage:
    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    text: str
    page_start: int
    page_end: int
    heading_name: str = ""
    sub_heading_name: str = ""
    h1: str = ""
    h2: str = ""

    @property
    def char_count(self):
        return len(self.text)


@dataclass(frozen=True)
class TextUnit:
    text: str
    page_number: int
    h1: str = ""
    h2: str = ""


@dataclass(frozen=True)
class IndexedDocumentResult:
    indexed_count: int
    extraction_source: str
    extracted_char_count: int
    text_pages: int
    total_pages: int
    embedding_model: str = ""

    @property
    def missing_text_pages(self):
        return max(0, self.total_pages - self.text_pages)

    @property
    def missing_text_note(self):
        if not self.missing_text_pages:
            return ""
        return f" {self.missing_text_pages} PDF page(s) had no selectable/OCR text."


class EmptyDocumentTextError(RuntimeError):
    pass


class NoDocumentChunksError(RuntimeError):
    pass


def require_env(*names):
    """Fail early with a readable message when a required secret/config is missing."""
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")


def detect_mime_type(filename):
    """This POC maps MIME type only from the file extension, as requested."""
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return MIME_TYPES.get(extension)


def normalize_extracted_text(text):
    """Normalize OCR/PDF text without flattening paragraph boundaries."""
    normalized_lines = []
    previous_was_blank = False

    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = WHITESPACE_RE.sub(" ", raw_line).strip()
        if line:
            normalized_lines.append(line)
            previous_was_blank = False
        elif normalized_lines and not previous_was_blank:
            normalized_lines.append("")
            previous_was_blank = True

    return "\n".join(normalized_lines).strip()


def join_pages_text(pages):
    return "\n\n".join(page.text for page in pages if page.text.strip())


def get_document_ai_layout_text(document_text, layout):
    text_anchor = getattr(layout, "text_anchor", None)
    if not text_anchor:
        return ""

    parts = []
    for segment in getattr(text_anchor, "text_segments", []) or []:
        start_index = int(getattr(segment, "start_index", 0) or 0)
        end_index = int(getattr(segment, "end_index", 0) or 0)
        if end_index > start_index:
            parts.append(document_text[start_index:end_index])

    return "".join(parts)


def extract_pages_with_document_ai(file_path, mime_type):
    """
    Send the uploaded file to Google Document AI and return OCR text per page.

    Document AI authentication is handled by Google Application Default Credentials.
    Set GOOGLE_APPLICATION_CREDENTIALS to your service account JSON file path.
    """
    require_env(
        "GOOGLE_CLOUD_PROJECT_ID",
        "GOOGLE_DOCUMENTAI_LOCATION",
        "GOOGLE_DOCUMENTAI_PROCESSOR_ID",
        "GOOGLE_APPLICATION_CREDENTIALS",
    )
    from google.api_core.client_options import ClientOptions
    from google.cloud import documentai

    project_id = os.getenv("GOOGLE_CLOUD_PROJECT_ID")
    location = os.getenv("GOOGLE_DOCUMENTAI_LOCATION")
    processor_id = os.getenv("GOOGLE_DOCUMENTAI_PROCESSOR_ID")

    client_options = ClientOptions(api_endpoint=f"{location}-documentai.googleapis.com")
    client = documentai.DocumentProcessorServiceClient(client_options=client_options)
    processor_name = client.processor_path(project_id, location, processor_id)

    with open(file_path, "rb") as document_file:
        file_content = document_file.read()

    raw_document = documentai.RawDocument(content=file_content, mime_type=mime_type)
    request_payload = documentai.ProcessRequest(
        name=processor_name,
        raw_document=raw_document,
    )

    result = client.process_document(request=request_payload)
    document = result.document
    document_text = document.text or ""
    pages = []

    for page_number, page in enumerate(getattr(document, "pages", []) or [], start=1):
        page_text = normalize_extracted_text(
            get_document_ai_layout_text(document_text, getattr(page, "layout", None))
        )
        if page_text:
            pages.append(TextPage(page_number=page_number, text=page_text))

    if not pages and document_text.strip():
        pages.append(TextPage(page_number=1, text=normalize_extracted_text(document_text)))

    total_pages = len(getattr(document, "pages", []) or []) or len(pages)
    return pages, total_pages


def extract_text_with_document_ai(file_path, mime_type):
    pages, _ = extract_pages_with_document_ai(file_path, mime_type)
    return join_pages_text(pages)


def extract_pdf_pages(file_path):
    """Extract embedded/selectable text from each PDF page without OCR."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Install pypdf to use RAG_ONLY PDF text extraction.") from exc

    try:
        with open(file_path, "rb") as document_file:
            reader = PdfReader(document_file)
            if reader.is_encrypted:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    raise RuntimeError("Encrypted PDFs are not supported in RAG_ONLY mode.")

            pages = []
            total_pages = len(reader.pages)
            for page_number, page in enumerate(reader.pages, start=1):
                page_text = normalize_extracted_text(page.extract_text() or "")
                if page_text:
                    pages.append(TextPage(page_number=page_number, text=page_text))
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Could not parse PDF text: {exc}") from exc

    return pages, total_pages


def extract_text_from_pdf(file_path):
    """Extract embedded/selectable text from a PDF without OCR."""
    pages, _ = extract_pdf_pages(file_path)
    return join_pages_text(pages)


def extract_pages_for_indexing(file_path, mime_type, rag_only=False):
    if rag_only:
        if mime_type != "application/pdf":
            raise RuntimeError(
                "RAG_ONLY mode only supports PDFs with embedded text. "
                "Disable RAG_ONLY to OCR images with Google Document AI."
            )
        pages, total_pages = extract_pdf_pages(file_path)
        return pages, "PDF text parser", total_pages

    pages, total_pages = extract_pages_with_document_ai(file_path, mime_type)
    return pages, "Google Document AI", total_pages


def extract_text_for_indexing(file_path, mime_type, rag_only=False):
    pages, extraction_source, _ = extract_pages_for_indexing(file_path, mime_type, rag_only)
    return join_pages_text(pages), extraction_source


def split_words_by_char_count(text, max_chars):
    chunks = []
    words = text.split()
    current_words = []
    current_length = 0

    for word in words:
        if len(word) > max_chars:
            if current_words:
                chunks.append(" ".join(current_words))
                current_words = []
                current_length = 0
            chunks.extend(word[index : index + max_chars] for index in range(0, len(word), max_chars))
            continue

        next_length = current_length + len(word) + (1 if current_words else 0)
        if current_words and next_length > max_chars:
            chunks.append(" ".join(current_words))
            current_words = [word]
            current_length = len(word)
        else:
            current_words.append(word)
            current_length = next_length

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def split_long_text(text, max_chars):
    text = " ".join(text.split())
    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    sentences = [sentence.strip() for sentence in SENTENCE_BOUNDARY_RE.split(text) if sentence.strip()]
    if len(sentences) <= 1:
        return split_words_by_char_count(text, max_chars)

    chunks = []
    current_sentences = []
    current_length = 0

    for sentence in sentences:
        if len(sentence) > max_chars:
            if current_sentences:
                chunks.append(" ".join(current_sentences))
                current_sentences = []
                current_length = 0
            chunks.extend(split_words_by_char_count(sentence, max_chars))
            continue

        next_length = current_length + len(sentence) + (1 if current_sentences else 0)
        if current_sentences and next_length > max_chars:
            chunks.append(" ".join(current_sentences))
            current_sentences = [sentence]
            current_length = len(sentence)
        else:
            current_sentences.append(sentence)
            current_length = next_length

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks


def normalize_heading_text(text):
    return WHITESPACE_RE.sub(" ", text).strip(" :-")


def count_capitalized_words(words):
    return sum(1 for word in words if word[:1].isupper() or word.isupper())


def classify_heading_line(line):
    heading = normalize_heading_text(line)
    if not heading or len(heading) > 120:
        return None

    words = heading.split()
    if len(words) > 14:
        return None

    numbered_match = NUMBERED_HEADING_RE.match(heading)
    if numbered_match:
        return "h2" if "." in numbered_match.group(1) else "h1"

    if NAMED_HEADING_RE.match(heading):
        return "h1"

    letters = [character for character in heading if character.isalpha()]
    if (
        len(words) >= 2
        and letters
        and len(words) <= 10
        and heading.upper() == heading
    ):
        return "h1"

    if heading.endswith(":") and len(words) <= 10:
        return "h2"

    if heading[-1:] in ".?!":
        return None

    capitalized_words = count_capitalized_words(words)
    if 2 <= len(words) <= 8 and capitalized_words >= max(1, len(words) - 1):
        return "h2"

    return None


def split_page_text_into_units(page_text, page_number, chunk_size, current_h1="", current_h2=""):
    units = []
    for paragraph in PARAGRAPH_BREAK_RE.split(normalize_extracted_text(page_text)):
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        if not lines:
            continue
        content_lines = []

        for line in lines:
            heading_level = classify_heading_line(line)
            if heading_level == "h1":
                current_h1 = normalize_heading_text(line)
                current_h2 = ""
                continue
            if heading_level == "h2":
                current_h2 = normalize_heading_text(line)
                continue
            content_lines.append(line)

        content_text = " ".join(content_lines).strip()
        if not content_text:
            continue

        for unit_text in split_long_text(content_text, chunk_size):
            units.append(
                TextUnit(
                    text=unit_text,
                    page_number=page_number,
                    h1=current_h1,
                    h2=current_h2,
                )
            )

    return units, current_h1, current_h2


def chunk_units_length(units):
    if not units:
        return 0
    return sum(len(unit.text) for unit in units) + (2 * (len(units) - 1))


def select_overlap_units(units, overlap, chunk_size):
    if overlap <= 0:
        return []

    selected = []
    selected_length = 0
    for unit in reversed(units):
        selected.insert(0, unit)
        selected_length = chunk_units_length(selected)
        if selected_length >= overlap:
            break

    if selected_length >= chunk_size:
        return []
    return selected


def build_text_chunk(chunk_index, units):
    chunk_text = "\n\n".join(unit.text for unit in units).strip()
    page_numbers = [unit.page_number for unit in units]
    h1 = next((unit.h1 for unit in reversed(units) if unit.h1), "")
    h2 = next((unit.h2 for unit in reversed(units) if unit.h2), "")
    return TextChunk(
        chunk_index=chunk_index,
        text=chunk_text,
        page_start=min(page_numbers),
        page_end=max(page_numbers),
        heading_name=h1,
        sub_heading_name=h2,
        h1=h1,
        h2=h2,
    )


def section_key(unit):
    return unit.h1, unit.h2


def split_pages_into_chunks(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Create page-aware chunks on paragraph/sentence boundaries with overlap."""
    chunk_size = max(1, chunk_size)
    overlap = max(0, min(overlap, chunk_size - 1))

    units = []
    current_h1 = ""
    current_h2 = ""
    for page in pages:
        page_units, current_h1, current_h2 = split_page_text_into_units(
            page.text,
            page.page_number,
            chunk_size,
            current_h1=current_h1,
            current_h2=current_h2,
        )
        units.extend(page_units)

    chunks = []
    current_units = []

    for unit in units:
        section_changed = (
            bool(current_units)
            and section_key(current_units[-1]) != section_key(unit)
        )
        if section_changed:
            chunks.append(build_text_chunk(len(chunks), current_units))
            current_units = []

        can_add = (
            not current_units
            or chunk_units_length(current_units) + len(unit.text) + 2 <= chunk_size
        )
        if can_add:
            current_units.append(unit)
            continue

        if current_units:
            chunks.append(build_text_chunk(len(chunks), current_units))
            current_units = select_overlap_units(current_units, overlap, chunk_size)

        if current_units and chunk_units_length(current_units) + len(unit.text) + 2 > chunk_size:
            current_units = []

        current_units.append(unit)

    if current_units:
        chunks.append(build_text_chunk(len(chunks), current_units))

    return chunks


def split_text_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Backward-compatible text splitter used by local checks/tests."""
    page = TextPage(page_number=1, text=normalize_extracted_text(text))
    return [chunk.text for chunk in split_pages_into_chunks([page], chunk_size, overlap)]


def chunk_page_label(chunk):
    if chunk.page_start == chunk.page_end:
        return f"Page {chunk.page_start}"
    return f"Pages {chunk.page_start}-{chunk.page_end}"


def build_gemini_vectors(
    chunks,
    embeddings,
    source_filename,
    document_id,
    extraction_source,
    total_pages,
    extracted_char_count,
):
    if not chunks:
        return []
    if len(chunks) != len(embeddings):
        raise RuntimeError(f"Created {len(chunks)} chunks but received {len(embeddings)} embeddings.")

    vectors = []
    for chunk, embedding in zip(chunks, embeddings):
        vectors.append(
            {
                "id": f"{Path(source_filename).stem}-{document_id}-{chunk.chunk_index:04d}",
                "values": embedding,
                "metadata": {
                    "source_filename": source_filename,
                    "document_id": document_id,
                    "chunk_index": chunk.chunk_index,
                    "chunk_text": chunk.text,
                    "chunk_char_count": chunk.char_count,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "page_label": chunk_page_label(chunk),
                    "heading_name": chunk.heading_name,
                    "sub_heading_name": chunk.sub_heading_name,
                    "h1": chunk.h1,
                    "h2": chunk.h2,
                    "total_chunks": len(chunks),
                    "total_pages": total_pages,
                    "extracted_char_count": extracted_char_count,
                    "extraction_source": extraction_source,
                },
            }
        )

    return vectors


def build_hf_vectors(chunks, embeddings, source_filename, embedding_model, llm_model):
    if not chunks:
        return []
    if len(chunks) != len(embeddings):
        raise RuntimeError(f"Created {len(chunks)} chunks but received {len(embeddings)} embeddings.")

    document_id = uuid.uuid4().hex
    return [
        {
            "id": f"{Path(source_filename).stem}-{document_id}-{chunk.chunk_index:04d}",
            "values": embedding,
            "metadata": {
                "source_filename": source_filename,
                "document_id": document_id,
                "chunk_index": chunk.chunk_index,
                "chunk_text": chunk.text,
                "page_label": chunk_page_label(chunk),
                "heading_name": chunk.heading_name,
                "sub_heading_name": chunk.sub_heading_name,
                "h1": chunk.h1,
                "h2": chunk.h2,
                "total_chunks": len(chunks),
                "embedding_model": embedding_model,
                "llm_model": llm_model,
            },
        }
        for chunk, embedding in zip(chunks, embeddings)
    ]


def get_embedding_values(embedding_item):
    """Convert google-genai embedding objects into plain vector lists."""
    if isinstance(embedding_item, list):
        return embedding_item

    if isinstance(embedding_item, dict):
        if "values" in embedding_item:
            return list(embedding_item["values"])
        nested_embedding = embedding_item.get("embedding")
        if isinstance(nested_embedding, list):
            return nested_embedding
        if isinstance(nested_embedding, dict) and "values" in nested_embedding:
            return list(nested_embedding["values"])

    if hasattr(embedding_item, "values"):
        return list(embedding_item.values)

    nested_embedding = getattr(embedding_item, "embedding", None)
    if nested_embedding is not None:
        if isinstance(nested_embedding, list):
            return nested_embedding
        if hasattr(nested_embedding, "values"):
            return list(nested_embedding.values)

    raise RuntimeError("Could not read embedding values from Gemini response.")


def batched(items, batch_size):
    batch_size = max(1, batch_size)
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def read_embedding_response(response, expected_count):
    raw_embeddings = getattr(response, "embeddings", None)
    if raw_embeddings is None and isinstance(response, dict):
        raw_embeddings = response.get("embeddings")
    if not raw_embeddings:
        raise RuntimeError("Gemini did not return embeddings.")

    embeddings = [get_embedding_values(item) for item in raw_embeddings]
    if len(embeddings) != expected_count:
        raise RuntimeError(
            f"Gemini returned {len(embeddings)} embeddings for {expected_count} text item(s)."
        )
    return embeddings


def log_progress(label, completed, total, detail=None):
    if total <= 0:
        return

    percent = min(100, (completed / total) * 100)
    detail_text = f" | {detail}" if detail else ""
    logger.info(
        "%s: %s/%s complete (%.1f%%)%s",
        label,
        completed,
        total,
        percent,
        detail_text,
    )


def embed_texts(texts, task_type="RETRIEVAL_DOCUMENT", progress_label=None):
    """Generate embeddings with Gemini."""
    if not texts:
        return []

    require_env("GEMINI_API_KEY")

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    try:
        embeddings = []
        total_texts = len(texts)
        label = progress_label or f"Gemini embedding {task_type.lower()}"
        logger.info(
            "%s started for %s text item(s) using %s",
            label,
            total_texts,
            GEMINI_EMBEDDING_MODEL,
        )

        if "gemini-embedding-2" in GEMINI_EMBEDDING_MODEL:
            for item_number, text in enumerate(texts, start=1):
                response = client.models.embed_content(
                    model=GEMINI_EMBEDDING_MODEL,
                    contents=text,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                embeddings.extend(read_embedding_response(response, expected_count=1))
                log_progress(label, item_number, total_texts)

            logger.info("%s finished with %s embedding(s)", label, len(embeddings))
            return embeddings

        embedding_batch_size = max(1, EMBEDDING_BATCH_SIZE)
        total_batches = (total_texts + embedding_batch_size - 1) // embedding_batch_size
        completed_texts = 0
        for batch_number, batch in enumerate(batched(texts, embedding_batch_size), start=1):
            response = client.models.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            embeddings.extend(read_embedding_response(response, expected_count=len(batch)))
            completed_texts += len(batch)
            log_progress(
                label,
                completed_texts,
                total_texts,
                detail=f"batch {batch_number}/{total_batches}",
            )

        logger.info("%s finished with %s embedding(s)", label, len(embeddings))
        return embeddings
    finally:
        client.close()


def get_sentence_transformer():
    global _sentence_transformer

    if _sentence_transformer is None:
        from sentence_transformers import SentenceTransformer

        _sentence_transformer = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)

    return _sentence_transformer


def embed_hf_texts(texts, progress_label=None):
    if not texts:
        return []

    label = progress_label or "HuggingFace embedding"
    total_texts = len(texts)
    embedding_batch_size = max(1, EMBEDDING_BATCH_SIZE)
    total_batches = (total_texts + embedding_batch_size - 1) // embedding_batch_size
    completed_texts = 0
    embeddings = []
    model = get_sentence_transformer()

    logger.info(
        "%s started for %s text item(s) using %s",
        label,
        total_texts,
        SENTENCE_TRANSFORMER_MODEL,
    )

    for batch_number, batch in enumerate(
        batched(texts, embedding_batch_size),
        start=1,
    ):
        batch_embeddings = model.encode(
            batch,
            batch_size=embedding_batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        if len(batch) == 1 and getattr(batch_embeddings, "ndim", 0) == 1:
            batch_embeddings = [batch_embeddings]

        embeddings.extend(batch_embeddings)
        completed_texts += len(batch)
        log_progress(
            label,
            completed_texts,
            total_texts,
            detail=f"batch {batch_number}/{total_batches}",
        )

    logger.info("%s finished with %s embedding(s)", label, len(embeddings))
    return [embedding.astype(float).tolist() for embedding in embeddings]


def _extract_document(file_path, mime_type, rag_only, log_prefix):
    logger.info("%s extraction started: %s (%s)", log_prefix, file_path, mime_type)
    pages, extraction_source, total_pages = extract_pages_for_indexing(
        file_path,
        mime_type,
        rag_only=rag_only,
    )
    extracted_char_count = len(join_pages_text(pages))
    logger.info(
        "%s text extraction finished using %s: %s characters from %s/%s page(s)",
        log_prefix,
        extraction_source,
        extracted_char_count,
        len(pages),
        total_pages,
    )
    return pages, extraction_source, total_pages, extracted_char_count


def _chunk_document(pages, source_filename, log_prefix):
    chunks = split_pages_into_chunks(pages)
    logger.info("%s chunking finished for %s: %s chunk(s)", log_prefix, source_filename, len(chunks))
    if not chunks:
        raise NoDocumentChunksError("No chunks were created from the uploaded document.")
    return chunks


def index_gemini_document(file_path, original_filename, mime_type, rag_only=False):
    logger.info("Upload started: %s (%s)", original_filename, mime_type)
    pages, extraction_source, total_pages, extracted_char_count = _extract_document(
        file_path,
        mime_type,
        rag_only,
        "Gemini",
    )
    if not pages or extracted_char_count == 0:
        message = (
            "RAG_ONLY PDF parsing did not find embedded text in this file."
            if rag_only
            else "Document AI did not return any text for this file."
        )
        raise EmptyDocumentTextError(message)

    chunks = _chunk_document(pages, original_filename, "Gemini")
    embeddings = embed_texts(
        [chunk.text for chunk in chunks],
        task_type="RETRIEVAL_DOCUMENT",
        progress_label=f"Embedding {original_filename}",
    )
    vectors = build_gemini_vectors(
        chunks=chunks,
        embeddings=embeddings,
        source_filename=original_filename,
        document_id=uuid.uuid4().hex,
        extraction_source=extraction_source,
        total_pages=total_pages,
        extracted_char_count=extracted_char_count,
    )
    indexed_count = database.upsert_vectors(
        index_name=database.PINECONE_INDEX_NAME,
        namespace=database.PINECONE_NAMESPACE,
        vectors=vectors,
        progress_label="Pinecone upsert",
        log_progress=log_progress,
    )

    return IndexedDocumentResult(
        indexed_count=indexed_count,
        extraction_source=extraction_source,
        extracted_char_count=extracted_char_count,
        text_pages=len(pages),
        total_pages=total_pages,
        embedding_model=GEMINI_EMBEDDING_MODEL,
    )


def index_hf_document(file_path, original_filename, mime_type, rag_only=False, llm_model=""):
    logger.info("HF upload started: %s (%s)", original_filename, mime_type)
    pages, extraction_source, total_pages, extracted_char_count = _extract_document(
        file_path,
        mime_type,
        rag_only,
        "HF",
    )
    if not pages or extracted_char_count == 0:
        raise EmptyDocumentTextError(
            f"{extraction_source} did not return any text for this file."
        )

    chunks = _chunk_document(pages, original_filename, "HF")
    embeddings = embed_hf_texts(
        [chunk.text for chunk in chunks],
        progress_label=f"Embedding {original_filename}",
    )
    vectors = build_hf_vectors(
        chunks=chunks,
        embeddings=embeddings,
        source_filename=original_filename,
        embedding_model=SENTENCE_TRANSFORMER_MODEL,
        llm_model=llm_model,
    )
    indexed_count = database.upsert_vectors(
        index_name=database.HF_PINECONE_INDEX_NAME,
        namespace=database.HF_PINECONE_NAMESPACE,
        vectors=vectors,
        progress_label="HF Pinecone upsert",
        log_progress=log_progress,
    )

    return IndexedDocumentResult(
        indexed_count=indexed_count,
        extraction_source=extraction_source,
        extracted_char_count=extracted_char_count,
        text_pages=len(pages),
        total_pages=total_pages,
        embedding_model=SENTENCE_TRANSFORMER_MODEL,
    )
