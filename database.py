import logging
import os
import time

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec


load_dotenv()
logger = logging.getLogger(__name__)

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "hr-policy-rag")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "hr_policies_poc")
HF_PINECONE_INDEX_NAME = os.getenv(
    "HF_PINECONE_INDEX_NAME",
    f"{PINECONE_INDEX_NAME}-hf",
)
HF_PINECONE_NAMESPACE = os.getenv(
    "HF_PINECONE_NAMESPACE",
    PINECONE_NAMESPACE,
)
PINECONE_UPSERT_BATCH_SIZE = int(os.getenv("PINECONE_UPSERT_BATCH_SIZE", "100"))


def require_env(*names):
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")


def list_pinecone_index_names(pinecone_client):
    """Handle the Pinecone SDK list response and return plain index names."""
    indexes = pinecone_client.list_indexes()
    if hasattr(indexes, "names"):
        return indexes.names()
    return [index["name"] if isinstance(index, dict) else index.name for index in indexes]


def wait_for_pinecone_index(pinecone_client, index_name):
    """New serverless indexes can take a short time before accepting vectors."""
    for _ in range(30):
        description = pinecone_client.describe_index(index_name)
        status = getattr(description, "status", {})
        ready = status.get("ready") if isinstance(status, dict) else getattr(status, "ready", False)
        if ready:
            return
        time.sleep(2)

    raise RuntimeError(f"Pinecone index '{index_name}' was created but is not ready yet.")


def get_pinecone_index(index_name, create=False, dimension=None):
    require_env("PINECONE_API_KEY")
    pinecone_client = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_exists = index_name in list_pinecone_index_names(pinecone_client)

    if not index_exists and not create:
        return None

    if not index_exists:
        pinecone_client.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        wait_for_pinecone_index(pinecone_client, index_name)

    return pinecone_client.Index(index_name)


def pinecone_namespace_not_found(exc):
    error_text = str(exc).lower()
    status = getattr(exc, "status", None) or getattr(exc, "status_code", None)
    return status == 404 or "namespace not found" in error_text


def clear_existing_source_vectors(index, namespace, source_filename):
    """Avoid mixing stale chunks when the same policy file is re-uploaded."""
    try:
        index.delete(
            namespace=namespace,
            filter={"source_filename": {"$eq": source_filename}},
        )
    except Exception as exc:
        if pinecone_namespace_not_found(exc):
            return
        raise


def display_chunk_number(chunk_index):
    """Convert the zero-based stored chunk index into a user-facing number."""
    try:
        return int(chunk_index) + 1
    except (TypeError, ValueError):
        return chunk_index or "unknown"


def batched(items, batch_size):
    for index in range(0, len(items), batch_size):
        yield items[index : index + batch_size]


def upsert_vectors(
    *,
    index_name,
    namespace,
    vectors,
    progress_label,
    log_progress,
):
    index = get_pinecone_index(
        index_name,
        create=True,
        dimension=len(vectors[0]["values"]),
    )
    source_filename = vectors[0]["metadata"]["source_filename"]
    clear_existing_source_vectors(index, namespace, source_filename)

    total_vectors = len(vectors)
    upsert_batch_size = max(1, PINECONE_UPSERT_BATCH_SIZE)
    total_batches = (total_vectors + upsert_batch_size - 1) // upsert_batch_size
    upserted_vectors = 0

    logger.info("%s started for %s vector(s)", progress_label, total_vectors)
    for batch_number, vector_batch in enumerate(batched(vectors, upsert_batch_size), start=1):
        index.upsert(vectors=vector_batch, namespace=namespace)
        upserted_vectors += len(vector_batch)
        log_progress(
            progress_label,
            upserted_vectors,
            total_vectors,
            detail=f"batch {batch_number}/{total_batches}",
        )

    return len(vectors)


def get_match_value(match, key, default=None):
    """Read Pinecone match fields whether the SDK returns dicts or objects."""
    if isinstance(match, dict):
        return match.get(key, default)
    return getattr(match, key, default)


def query_snippets(*, index_name, namespace, question_embedding, top_k):
    """Query Pinecone and return source snippets from matching chunks."""
    index = get_pinecone_index(index_name)
    if index is None:
        return []

    logger.info("Pinecone retrieval query using top_k=%s", top_k)
    try:
        results = index.query(
            vector=question_embedding,
            top_k=top_k,
            include_metadata=True,
            namespace=namespace,
        )
    except Exception as exc:
        if pinecone_namespace_not_found(exc):
            return []
        raise

    matches = getattr(results, "matches", None)
    if matches is None and isinstance(results, dict):
        matches = results.get("matches", [])

    snippets = []
    for match in matches or []:
        metadata = get_match_value(match, "metadata", {}) or {}
        chunk_index = metadata.get("chunk_index", "unknown")
        snippets.append(
            {
                "score": get_match_value(match, "score"),
                "source_filename": metadata.get("source_filename", "unknown"),
                "chunk_index": chunk_index,
                "chunk_number": display_chunk_number(chunk_index),
                "chunk_text": metadata.get("chunk_text", ""),
                "page_label": metadata.get("page_label", ""),
                "page_start": metadata.get("page_start"),
                "page_end": metadata.get("page_end"),
                "heading_name": metadata.get("heading_name", ""),
                "sub_heading_name": metadata.get("sub_heading_name", ""),
                "h1": metadata.get("h1", metadata.get("heading_name", "")),
                "h2": metadata.get("h2", metadata.get("sub_heading_name", "")),
                "total_chunks": metadata.get("total_chunks"),
            }
        )

    return snippets


def retrieve_relevant_chunks(question_embedding, candidate_count):
    return query_snippets(
        index_name=PINECONE_INDEX_NAME,
        namespace=PINECONE_NAMESPACE,
        question_embedding=question_embedding,
        top_k=candidate_count,
    )


def retrieve_hf_relevant_chunks(question_embedding, candidate_count):
    return query_snippets(
        index_name=HF_PINECONE_INDEX_NAME,
        namespace=HF_PINECONE_NAMESPACE,
        question_embedding=question_embedding,
        top_k=candidate_count,
    )
