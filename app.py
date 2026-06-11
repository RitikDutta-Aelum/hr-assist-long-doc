import os
import json
import logging
import re
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, flash, redirect, render_template, request, url_for
from google import genai
from google.genai import types
from werkzeug.utils import secure_filename

import database
import etl


load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "WARNING").upper()
AGENT_LOG_LEVEL = os.getenv("AGENT_LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.WARNING),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)
logger.setLevel(getattr(logging, AGENT_LOG_LEVEL, logging.INFO))

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


TRUE_ENV_VALUES = {"1", "true", "yes", "y", "on"}
FALSE_ENV_VALUES = {"0", "false", "no", "n", "off"}


def read_bool_env(name, default=False):
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    normalized_value = raw_value.strip().lower()
    if normalized_value in TRUE_ENV_VALUES:
        return True
    if normalized_value in FALSE_ENV_VALUES:
        return False

    raise RuntimeError(
        f"{name} must be one of: "
        f"{', '.join(sorted(TRUE_ENV_VALUES | FALSE_ENV_VALUES))}"
    )


app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "dev-only-change-me")
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
app.config["RAG_ONLY"] = read_bool_env("RAG_ONLY", default=False)

GEMINI_GENERATION_MODEL = os.getenv("GEMINI_GENERATION_MODEL", "gemini-2.5-flash")

TOP_K = int(os.getenv("TOP_K", "3"))
MAX_QUESTIONS_PER_ASK = max(1, int(os.getenv("MAX_QUESTIONS_PER_ASK", "6")))
RERANK_CANDIDATE_COUNT = max(
    TOP_K,
    int(os.getenv("RERANK_CANDIDATE_COUNT", str(TOP_K))),
)
RERANK_VECTOR_WEIGHT = float(os.getenv("RERANK_VECTOR_WEIGHT", "0.45"))
RERANK_TEXT_WEIGHT = float(os.getenv("RERANK_TEXT_WEIGHT", "0.35"))
RERANK_HEADING_WEIGHT = float(os.getenv("RERANK_HEADING_WEIGHT", "0.20"))
MIN_RETRIEVAL_SCORE = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.30"))
MAX_CONTEXT_CHARS_PER_QUESTION = int(os.getenv("MAX_CONTEXT_CHARS_PER_QUESTION", "1800"))
MAX_STRUCTURED_PROMPT_CHARS = int(os.getenv("MAX_STRUCTURED_PROMPT_CHARS", "12000"))

NOT_FOUND_ANSWER = "Information not found in the database."
NO_RELEVANT_CONTEXT = "NO_RELEVANT_CONTEXT_FOUND"
TOKEN_RE = re.compile(r"[a-z0-9]+")
QUESTION_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*]+|\d+[.)])\s*")
QUESTION_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
QUESTION_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")
STRUCTURED_ANSWER_MARKER_RE = re.compile(r"(?im)^\s*QUESTION\s+(\d+)\s*:\s*")
RERANK_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "could",
    "do",
    "does",
    "each",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "know",
    "make",
    "made",
    "makes",
    "making",
    "of",
    "on",
    "or",
    "our",
    "please",
    "should",
    "tell",
    "than",
    "the",
    "then",
    "to",
    "what",
    "when",
    "where",
    "who",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
}


def require_env(*names):
    """Fail early with a readable message when a required secret/config is missing."""
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")


def tokenize_for_reranking(text):
    return {
        token
        for token in TOKEN_RE.findall((text or "").lower())
        if len(token) > 1 and token not in RERANK_STOPWORDS
    }


def overlap_score(query_terms, candidate_text):
    if not query_terms:
        return 0.0
    candidate_terms = tokenize_for_reranking(candidate_text)
    if not candidate_terms:
        return 0.0
    return len(query_terms & candidate_terms) / len(query_terms)


def as_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalized_vector_scores(snippets):
    scores = [as_float(snippet.get("score")) for snippet in snippets]
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)
    if max_score == min_score:
        return [max(0.0, min(1.0, score)) for score in scores]

    return [(score - min_score) / (max_score - min_score) for score in scores]


def snippet_heading_text(snippet):
    return " ".join(
        text
        for text in (
            snippet.get("heading_name"),
            snippet.get("sub_heading_name"),
            snippet.get("h1"),
            snippet.get("h2"),
        )
        if text
    )


def snippet_heading_label(snippet):
    h1 = snippet.get("h1") or snippet.get("heading_name")
    h2 = snippet.get("h2") or snippet.get("sub_heading_name")
    if h1 and h2:
        return f" | {h1} > {h2}"
    if h1:
        return f" | {h1}"
    if h2:
        return f" | {h2}"
    return ""


def rerank_snippets(snippets, question, top_k=TOP_K):
    if not snippets:
        return []

    query_terms = tokenize_for_reranking(question)
    if not query_terms:
        return snippets[:top_k]

    vector_scores = normalized_vector_scores(snippets)
    reranked = []
    for original_rank, snippet in enumerate(snippets):
        heading_text = snippet_heading_text(snippet)
        body_overlap = overlap_score(query_terms, snippet.get("chunk_text", ""))
        heading_overlap = overlap_score(query_terms, heading_text)
        vector_score = vector_scores[original_rank] if original_rank < len(vector_scores) else 0.0
        rerank_score = (
            (RERANK_VECTOR_WEIGHT * vector_score)
            + (RERANK_TEXT_WEIGHT * body_overlap)
            + (RERANK_HEADING_WEIGHT * heading_overlap)
        )
        reranked_snippet = dict(snippet)
        reranked_snippet["rerank_score"] = rerank_score
        reranked_snippet["original_rank"] = original_rank + 1
        reranked.append(reranked_snippet)

    reranked.sort(
        key=lambda snippet: (
            snippet["rerank_score"],
            as_float(snippet.get("score")),
            -snippet["original_rank"],
        ),
        reverse=True,
    )
    return reranked[:top_k]


def retrieve_relevant_chunks(question_embedding, question=None):
    """Retrieve stored chunks, then apply app-level reranking."""
    logger.info(
        "Retrieving relevant chunks using top_k=%s; rerank_top_k=%s",
        RERANK_CANDIDATE_COUNT,
        TOP_K,
    )
    snippets = database.retrieve_relevant_chunks(question_embedding, RERANK_CANDIDATE_COUNT)
    return rerank_snippets(snippets, question, top_k=TOP_K)


def elapsed_seconds(started_at):
    return time.perf_counter() - started_at


def log_request_timing(log, label, started_at):
    log.info("%s completed in %.3fs", label, elapsed_seconds(started_at))


def retrieval_score(snippet):
    return as_float(snippet.get("score"))


def filter_snippets_by_relevance(snippets, min_score=MIN_RETRIEVAL_SCORE):
    """Keep only retrieved chunks whose vector similarity clears the threshold."""
    if not snippets:
        return []

    filtered = [
        snippet
        for snippet in snippets
        if retrieval_score(snippet) >= min_score
    ]
    return filtered[:TOP_K]


def source_chunk_label(snippet):
    chunk_number = snippet.get("chunk_number", snippet.get("chunk_index", "unknown"))
    total_chunks = f" of {snippet['total_chunks']}" if snippet.get("total_chunks") else ""
    page_label = f" | {snippet['page_label']}" if snippet.get("page_label") else ""
    heading_label = snippet_heading_label(snippet)
    return (
        f"{snippet.get('source_filename', 'unknown')} | Chunk {chunk_number}"
        f"{total_chunks}{page_label}{heading_label}"
    )


def truncate_text(text, max_chars):
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    suffix = "\n[Context truncated]"
    cutoff = max(0, max_chars - len(suffix))
    trimmed = text[:cutoff].rsplit(" ", 1)[0].rstrip()
    return f"{trimmed or text[:cutoff].rstrip()}{suffix}"


def build_context(snippets, max_chars=MAX_CONTEXT_CHARS_PER_QUESTION):
    if not snippets:
        return NO_RELEVANT_CONTEXT

    context_parts = []
    for number, snippet in enumerate(snippets, start=1):
        context_parts.append(
            f"[{number}] {source_chunk_label(snippet)}\n"
            f"{snippet.get('chunk_text', '')}"
        )

    return truncate_text("\n\n".join(context_parts), max_chars)


def build_question_contexts(questions, question_embeddings, retrieve_fn, log=logger):
    """Retrieve and threshold context independently for each split question."""
    if len(questions) != len(question_embeddings):
        raise RuntimeError(
            f"Created {len(questions)} question(s) but received "
            f"{len(question_embeddings)} embedding(s)."
        )

    question_contexts = []
    all_snippets = []
    for question_number, (sub_question, question_embedding) in enumerate(
        zip(questions, question_embeddings),
        start=1,
    ):
        log.info("Querying for question %s: %s", question_number, sub_question)
        snippets = retrieve_fn(question_embedding, sub_question)
        filtered_snippets = filter_snippets_by_relevance(snippets)
        top_score = max((retrieval_score(snippet) for snippet in snippets), default=0.0)
        log.info(
            "Question %s retrieval top_score=%.4f threshold=%.4f kept=%s/%s",
            question_number,
            top_score,
            MIN_RETRIEVAL_SCORE,
            len(filtered_snippets),
            len(snippets),
        )
        if filtered_snippets:
            all_snippets.extend(filtered_snippets)

        question_contexts.append(
            {
                "number": question_number,
                "question": sub_question,
                "snippets": filtered_snippets,
            }
        )

    return question_contexts, dedupe_snippets(all_snippets)


def strip_source_section(answer):
    lines = []
    for line in answer.splitlines():
        normalized_line = line.strip().lower()
        if normalized_line.startswith(("source chunks:", "sources:", "source:")):
            break
        lines.append(line)

    return "\n".join(lines).strip()


def clean_answer(answer):
    answer = strip_source_section(answer.strip())
    if answer.lower().startswith("answer:"):
        answer = answer[len("answer:") :].strip()
    return strip_source_section(answer)


def clean_question_fragment(fragment):
    fragment = QUESTION_LIST_MARKER_RE.sub("", fragment.strip())
    return QUESTION_WHITESPACE_RE.sub(" ", fragment).strip()


def build_question_split_prompt(question):
    return f"""
Split the user's HR policy question into self-contained retrieval questions.

Rules:
- Return only a JSON array of strings.
- Do not answer the questions.
- Keep the user's original meaning.
- Split separate asks into separate questions.
- If context from the original question is needed by a split question, include that context in the split question.
- Resolve clear references like "it", "its", "that", "same", and "there" using the original question.
- Every split question must be self-contained and include the exact topic/entity it asks about.
- If a later question uses a pronoun or missing subject, replace it with the nearest previous concrete topic.
- If the user asked one question, return a one-item array.
- Return at most {MAX_QUESTIONS_PER_ASK} questions.

Example:
Original question: For employees on probation, what is the notice period and leave eligibility?
Output: ["For employees on probation, what is the notice period?", "For employees on probation, what is the leave eligibility?"]

Example:
Original question: what is clustering and what is grid search cv and what is its application
Output: ["What is clustering?", "What is grid search cv?", "What is grid search cv application?"]

Original question:
{question}
""".strip()


def parse_question_split_response(response_text):
    response_text = (response_text or "").strip()
    if not response_text:
        return []

    if response_text.startswith("```"):
        response_text = re.sub(r"^```(?:json)?\s*", "", response_text, flags=re.IGNORECASE)
        response_text = re.sub(r"\s*```$", "", response_text).strip()

    try:
        parsed = json.loads(response_text)
    except json.JSONDecodeError:
        match = QUESTION_JSON_ARRAY_RE.search(response_text)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []

    if isinstance(parsed, dict):
        parsed = parsed.get("questions", [])
    if not isinstance(parsed, list):
        return []

    return [item.strip() for item in parsed if isinstance(item, str) and item.strip()]


def split_user_questions_with_gemini(question):
    require_env("GEMINI_API_KEY")
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    try:
        response = client.models.generate_content(
            model=GEMINI_GENERATION_MODEL,
            contents=build_question_split_prompt(question),
            config=types.GenerateContentConfig(temperature=0),
        )
        return parse_question_split_response(response.text)
    finally:
        client.close()


def normalize_split_questions(raw_questions):
    if isinstance(raw_questions, str):
        raw_questions = [raw_questions]
    if not raw_questions:
        return []

    questions = []
    for raw_question in raw_questions:
        cleaned_question = clean_question_fragment(raw_question)
        if cleaned_question and cleaned_question not in questions:
            questions.append(cleaned_question)
        if len(questions) >= MAX_QUESTIONS_PER_ASK:
            break

    return questions


def log_split_questions(questions):
    logger.info("Split question count: %s", len(questions))
    for number, sub_question in enumerate(questions, start=1):
        logger.info("Split question %s: %s", number, sub_question)


def split_user_questions(question, llm_splitter=None):
    question = " ".join(question.split())
    if not question:
        return []

    splitter = llm_splitter or split_user_questions_with_gemini
    try:
        raw_questions = splitter(question)
    except Exception as exc:
        logger.warning("LLM question split failed; using original query as one question: %s", exc)
        raw_questions = []

    questions = normalize_split_questions(raw_questions)
    if not questions:
        fallback_question = clean_question_fragment(question)
        questions = [fallback_question] if fallback_question else []

    log_split_questions(questions)
    return questions


def dedupe_snippets(snippets):
    deduped = []
    seen = set()
    for snippet in snippets:
        key = (
            snippet.get("source_filename"),
            snippet.get("chunk_index"),
            snippet.get("chunk_number"),
            snippet.get("page_start"),
            snippet.get("page_end"),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(snippet)

    return deduped


def format_multi_question_answer(question_answers):
    return "\n\n".join(
        f"{number}. {question}\n{answer}"
        for number, (question, answer) in enumerate(question_answers, start=1)
    )


def structured_answer_labels(question_contexts):
    return "\n\n".join(
        f"QUESTION {item['number']}: <answer>"
        for item in question_contexts
    )


def build_structured_prompt_with_context_limit(question_contexts, context_char_limit):
    question_blocks = []
    for item in question_contexts:
        context = build_context(item["snippets"], max_chars=context_char_limit)
        question_blocks.append(
            f"QUESTION {item['number']}: {item['question']}\n\n"
            f"CONTEXT {item['number']}: {context}"
        )

    block_separator = "\n\n==================================================\n\n"
    return f"""
You are a strict RAG assistant.

Rules:

1. Each question is independent.
2. Use ONLY its corresponding context.
3. Never use another question's context.
4. If context is insufficient, respond exactly with:
   "{NOT_FOUND_ANSWER}"
5. Do not hallucinate.
6. Do not use prior knowledge.
7. If a context block is exactly {NO_RELEVANT_CONTEXT}, respond exactly with:
   "{NOT_FOUND_ANSWER}"
8. Do not list source names, chunk numbers, page numbers, or a "Source chunks" section.

==================================================

{block_separator.join(question_blocks)}

==================================================

Return format:

{structured_answer_labels(question_contexts)}
""".strip()


def build_structured_rag_prompt(question_contexts):
    """Build the single batched generation prompt while keeping context isolated."""
    prompt = build_structured_prompt_with_context_limit(
        question_contexts,
        MAX_CONTEXT_CHARS_PER_QUESTION,
    )
    if len(prompt) <= MAX_STRUCTURED_PROMPT_CHARS:
        return prompt

    reduced_context_limit = max(
        500,
        (MAX_STRUCTURED_PROMPT_CHARS - 1600) // max(1, len(question_contexts)),
    )
    return build_structured_prompt_with_context_limit(
        question_contexts,
        reduced_context_limit,
    )


def normalize_not_found_answer(answer):
    answer = answer.strip().strip("\"'")
    if not answer:
        return NOT_FOUND_ANSWER

    normalized = answer.lower()
    not_found = NOT_FOUND_ANSWER.lower()
    if normalized.startswith(not_found):
        return NOT_FOUND_ANSWER
    if normalized in {
        NO_RELEVANT_CONTEXT.lower(),
        "no relevant context found",
        "not found",
    }:
        return NOT_FOUND_ANSWER
    return answer


def parse_structured_responses(response_text, question_contexts):
    answers = [NOT_FOUND_ANSWER for _ in question_contexts]
    matches = list(STRUCTURED_ANSWER_MARKER_RE.finditer(response_text or ""))

    if not matches and len(question_contexts) == 1:
        answers[0] = normalize_not_found_answer(clean_answer(response_text or ""))
    else:
        for match_number, match in enumerate(matches):
            question_index = int(match.group(1)) - 1
            if question_index < 0 or question_index >= len(question_contexts):
                continue
            next_match = (
                matches[match_number + 1]
                if match_number + 1 < len(matches)
                else None
            )
            answer_text = (response_text or "")[
                match.end() : next_match.start() if next_match else None
            ]
            answers[question_index] = normalize_not_found_answer(clean_answer(answer_text))

    for index, item in enumerate(question_contexts):
        if not item["snippets"]:
            answers[index] = NOT_FOUND_ANSWER

    return [
        (item["question"], answers[index] or NOT_FOUND_ANSWER)
        for index, item in enumerate(question_contexts)
    ]


def answer_all_questions_once(question_contexts):
    """Ask Gemini to answer every split question in one generation call."""
    prompt = build_structured_rag_prompt(question_contexts)
    logger.info(
        "Structured RAG prompt built for %s question(s), %s characters",
        len(question_contexts),
        len(prompt),
    )

    require_env("GEMINI_API_KEY")
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    try:
        response = client.models.generate_content(
            model=GEMINI_GENERATION_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        return response.text or ""
    finally:
        client.close()


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", rag_only=app.config["RAG_ONLY"])


@app.route("/upload", methods=["POST"])
def upload_document():
    uploaded_file = request.files.get("document")
    if not uploaded_file or not uploaded_file.filename:
        if app.config["RAG_ONLY"]:
            flash("Please choose a PDF file to upload.", "error")
        else:
            flash("Please choose a PDF, PNG, JPG, or JPEG file to upload.", "error")
        return redirect(url_for("index"))

    mime_type = etl.detect_mime_type(uploaded_file.filename)
    if not mime_type:
        if app.config["RAG_ONLY"]:
            flash("Unsupported file type. Upload a PDF file.", "error")
        else:
            flash("Unsupported file type. Upload a PDF, PNG, JPG, or JPEG file.", "error")
        return redirect(url_for("index"))

    if app.config["RAG_ONLY"] and mime_type != "application/pdf":
        flash(
            "RAG_ONLY mode only supports PDFs with embedded text. "
            "Disable RAG_ONLY to OCR images with Google Document AI.",
            "error",
        )
        return redirect(url_for("index"))

    original_filename = secure_filename(uploaded_file.filename)
    saved_filename = f"{uuid.uuid4().hex}-{original_filename}"
    saved_path = UPLOAD_DIR / saved_filename
    uploaded_file.save(saved_path)

    try:
        indexed_document = etl.index_gemini_document(
            saved_path,
            original_filename,
            mime_type,
            rag_only=app.config["RAG_ONLY"],
        )
        flash(
            f"Uploaded and indexed {indexed_document.indexed_count} chunks from "
            f"{original_filename} using {indexed_document.extraction_source}. "
            f"Extracted {indexed_document.extracted_char_count:,} characters from "
            f"{indexed_document.text_pages}/{indexed_document.total_pages} page(s)."
            f"{indexed_document.missing_text_note}",
            "success",
        )
    except (etl.EmptyDocumentTextError, etl.NoDocumentChunksError) as exc:
        flash(str(exc), "error")
    except Exception as exc:
        logger.exception("Upload failed for %s", original_filename)
        flash(f"Upload failed: {exc}", "error")

    return redirect(url_for("index"))


@app.route("/ask", methods=["POST"])
def ask_question():
    request_started = time.perf_counter()
    question = request.form.get("question", "").strip()
    if not question:
        flash("Enter a question before asking.", "error")
        return redirect(url_for("index"))

    try:
        split_started = time.perf_counter()
        questions = split_user_questions(question)
        log_request_timing(logger, "Question splitting", split_started)
        if not questions:
            flash("Question splitting did not produce a usable question.", "error")
            return redirect(url_for("index"))

        embedding_started = time.perf_counter()
        question_embeddings = etl.embed_texts(questions, task_type="RETRIEVAL_QUERY")
        log_request_timing(logger, "Question embeddings", embedding_started)

        retrieval_started = time.perf_counter()
        question_contexts, snippets = build_question_contexts(
            questions,
            question_embeddings,
            retrieve_relevant_chunks,
        )
        log_request_timing(logger, "Question retrieval", retrieval_started)

        generation_started = time.perf_counter()
        response_text = answer_all_questions_once(question_contexts)
        question_answers = parse_structured_responses(response_text, question_contexts)
        log_request_timing(logger, "Batched answer generation", generation_started)

        answer = (
            format_multi_question_answer(question_answers)
            if len(question_answers) > 1
            else question_answers[0][1]
        )

        return render_template(
            "index.html",
            rag_only=app.config["RAG_ONLY"],
            question=question,
            answer=answer,
            snippets=snippets,
        )
    except Exception as exc:
        logger.exception("Question failed")
        flash(f"Question failed: {exc}", "error")
        return redirect(url_for("index"))
    finally:
        log_request_timing(logger, "Total question request", request_started)


if __name__ == "__main__":
    app.run(debug=True)
