import os
import logging
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

import app as gemini_app
import database
import etl


load_dotenv()
logger = logging.getLogger(__name__)
logger.setLevel(getattr(logging, gemini_app.AGENT_LOG_LEVEL, logging.INFO))

UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "dev-only-change-me")
app.config["RAG_ONLY"] = gemini_app.read_bool_env("RAG_ONLY", default=False)

QWEN_LLM_MODEL = os.getenv("QWEN_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
QWEN_MAX_INPUT_TOKENS = int(os.getenv("QWEN_MAX_INPUT_TOKENS", "4096"))
QWEN_MAX_NEW_TOKENS = int(os.getenv("QWEN_MAX_NEW_TOKENS", "256"))
QWEN_ANSWER_TOKENS_PER_QUESTION = int(os.getenv("QWEN_ANSWER_TOKENS_PER_QUESTION", "96"))
QWEN_BATCH_MAX_NEW_TOKENS = int(os.getenv("QWEN_BATCH_MAX_NEW_TOKENS", "512"))
QWEN_DEVICE = os.getenv("QWEN_DEVICE", "auto").strip().lower()

NOT_FOUND_ANSWER = gemini_app.NOT_FOUND_ANSWER

_qwen_tokenizer = None
_qwen_model = None


def retrieve_relevant_chunks(question_embedding, question=None):
    logger.info(
        "HF retrieving relevant chunks using top_k=%s; rerank_top_k=%s",
        gemini_app.RERANK_CANDIDATE_COUNT,
        gemini_app.TOP_K,
    )
    snippets = database.retrieve_hf_relevant_chunks(
        question_embedding,
        gemini_app.RERANK_CANDIDATE_COUNT,
    )
    return gemini_app.rerank_snippets(snippets, question, top_k=gemini_app.TOP_K)


def get_qwen_model():
    global _qwen_tokenizer, _qwen_model

    if _qwen_tokenizer is None or _qwen_model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _qwen_tokenizer = AutoTokenizer.from_pretrained(QWEN_LLM_MODEL)

        model_kwargs = {}
        if QWEN_DEVICE != "cpu" and torch.cuda.is_available():
            model_kwargs = {"device_map": "auto", "torch_dtype": "auto"}

        _qwen_model = AutoModelForCausalLM.from_pretrained(QWEN_LLM_MODEL, **model_kwargs)
        if not model_kwargs:
            _qwen_model.to("cpu")
        _qwen_model.eval()

    return _qwen_tokenizer, _qwen_model


def run_qwen(prompt, system_content=None, max_new_tokens=None):
    import torch

    tokenizer, model = get_qwen_model()
    messages = [
        {
            "role": "system",
            "content": system_content
            or (
                "You are a policy Q&A assistant. Answer only the current "
                "question from the provided context. Keep separate questions "
                "and question parts separate. Do not guess or use outside "
                "knowledge. If the context does not contain the answer, reply "
                f"exactly: {NOT_FOUND_ANSWER}"
            ),
        },
        {"role": "user", "content": prompt},
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=QWEN_MAX_INPUT_TOKENS,
    )
    inputs = {key: value.to(next(model.parameters()).device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or QWEN_MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def split_user_questions_with_qwen(question):
    response_text = run_qwen(
        gemini_app.build_question_split_prompt(question),
        system_content=(
            "You split user questions into self-contained retrieval questions. "
            "Return only the requested JSON array and do not answer the questions."
        ),
    )
    return gemini_app.parse_question_split_response(response_text)


def answer_all_questions_once(question_contexts):
    prompt = gemini_app.build_structured_rag_prompt(question_contexts)
    max_new_tokens = min(
        QWEN_BATCH_MAX_NEW_TOKENS,
        max(
            QWEN_MAX_NEW_TOKENS,
            len(question_contexts) * QWEN_ANSWER_TOKENS_PER_QUESTION,
        ),
    )
    logger.info(
        "HF structured RAG prompt built for %s question(s), %s characters, max_new_tokens=%s",
        len(question_contexts),
        len(prompt),
        max_new_tokens,
    )
    return run_qwen(
        prompt,
        system_content=(
            "You are a strict RAG assistant. Answer each QUESTION using only "
            "its matching CONTEXT. If the matching context is insufficient, "
            f"reply exactly: {NOT_FOUND_ANSWER}"
        ),
        max_new_tokens=max_new_tokens,
    )


@app.route("/", methods=["GET"])
def root():
    return redirect(url_for("index"))


@app.route("/hf", methods=["GET"])
def index():
    return render_template("index.html", rag_only=app.config["RAG_ONLY"])


@app.route("/hf/upload", methods=["POST"])
def upload_document():
    uploaded_file = request.files.get("document")
    upload_message = (
        "Please choose a PDF file to upload."
        if app.config["RAG_ONLY"]
        else "Please choose a PDF, PNG, JPG, or JPEG file to upload."
    )
    unsupported_message = (
        "Unsupported file type. Upload a PDF file."
        if app.config["RAG_ONLY"]
        else "Unsupported file type. Upload a PDF, PNG, JPG, or JPEG file."
    )

    if not uploaded_file or not uploaded_file.filename:
        flash(upload_message, "error")
        return redirect(url_for("index"))

    mime_type = etl.detect_mime_type(uploaded_file.filename)
    if not mime_type:
        flash(unsupported_message, "error")
        return redirect(url_for("index"))

    if app.config["RAG_ONLY"] and mime_type != "application/pdf":
        flash("RAG_ONLY mode only supports PDFs with embedded text.", "error")
        return redirect(url_for("index"))

    original_filename = secure_filename(uploaded_file.filename)
    saved_path = UPLOAD_DIR / f"{uuid.uuid4().hex}-{original_filename}"
    uploaded_file.save(saved_path)

    try:
        indexed_document = etl.index_hf_document(
            saved_path,
            original_filename,
            mime_type,
            rag_only=app.config["RAG_ONLY"],
            llm_model=QWEN_LLM_MODEL,
        )
    except (etl.EmptyDocumentTextError, etl.NoDocumentChunksError) as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    except Exception as exc:
        logger.exception("HF upload failed for %s", original_filename)
        flash(f"Upload failed: {exc}", "error")
        return redirect(url_for("index"))

    flash(
        f"Uploaded and indexed {indexed_document.indexed_count} chunks from "
        f"{original_filename} using {indexed_document.embedding_model}. "
        f"Extracted {indexed_document.extracted_char_count:,} characters from "
        f"{indexed_document.text_pages}/{indexed_document.total_pages} page(s)."
        f"{indexed_document.missing_text_note}",
        "success",
    )
    return redirect(url_for("index"))


@app.route("/hf/ask", methods=["POST"])
def ask_question():
    request_started = time.perf_counter()
    question = request.form.get("question", "").strip()
    if not question:
        flash("Enter a question before asking.", "error")
        return redirect(url_for("index"))

    try:
        split_started = time.perf_counter()
        questions = gemini_app.split_user_questions(
            question,
            llm_splitter=split_user_questions_with_qwen,
        )
        gemini_app.log_request_timing(logger, "HF question splitting", split_started)
        if not questions:
            flash("Question splitting did not produce a usable question.", "error")
            return redirect(url_for("index"))

        embedding_started = time.perf_counter()
        question_embeddings = etl.embed_hf_texts(questions)
        gemini_app.log_request_timing(logger, "HF question embeddings", embedding_started)

        retrieval_started = time.perf_counter()
        question_contexts, snippets = gemini_app.build_question_contexts(
            questions,
            question_embeddings,
            retrieve_relevant_chunks,
            log=logger,
        )
        gemini_app.log_request_timing(logger, "HF question retrieval", retrieval_started)

        generation_started = time.perf_counter()
        response_text = answer_all_questions_once(question_contexts)
        question_answers = gemini_app.parse_structured_responses(
            response_text,
            question_contexts,
        )
        gemini_app.log_request_timing(logger, "HF batched answer generation", generation_started)

        answer = (
            gemini_app.format_multi_question_answer(question_answers)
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
        logger.exception("HF question failed")
        flash(f"Question failed: {exc}", "error")
        return redirect(url_for("index"))
    finally:
        gemini_app.log_request_timing(logger, "HF total question request", request_started)


if __name__ == "__main__":
    app.run(debug=True)
