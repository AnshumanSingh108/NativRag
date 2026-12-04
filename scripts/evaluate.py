"""
Evaluate Nativ RAG performance on test datasets.

Computes BERTScore (Precision, Recall, F1), ROUGE-1 F1 and BLEU
comparing RAG-generated answers against ground-truth answers from
test.json. These are the metrics used in the MultiNativQA paper.

Supports both the QA-pair KB and the Country PDF KB,
and both the base and fine-tuned Ollama models.

Usage:
    # Fine-tuned model (falls back to the base model if not installed)
    # with the QA-pair KB, on the entire test set of all 3 countries
    python -m scripts.evaluate --kb qa --sample-size 0

    # Baseline: base model, same KB and test set
    python -m scripts.evaluate --kb qa --sample-size 0 --llm-model llama3.2

    # Country PDF KB instead
    python -m scripts.evaluate --kb country_pdf --sample-size 0

    # Quick check on one country
    python -m scripts.evaluate --country india --sample-size 20
"""

import argparse
import hashlib
import json
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np

# Add project root to path for config import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    DATA_DIR,
    SUPPORTED_COUNTRIES,
    QA_KB_PATH,
    QA_KB_COLLECTION,
    COUNTRY_KB_PATH,
    COUNTRY_KB_COLLECTION,
    BASE_LLM_MODEL,
    FINETUNED_LLM_MODEL,
    BERT_SCORE_MODEL,
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_TOP_K,
    EVALUATION_RESULTS_DIR,
)
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.generator import (
    Generator,
    NO_RAG_SYSTEM_PROMPT,
    RAG_PROMPTS,
    resolve_model,
)
from src.metrics import rouge1_f1, sentence_bleu

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_test_split(country: str) -> List[Dict[str, Any]]:
    """Load test records for a given country."""

    file_path = DATA_DIR / country / "test.json"

    if not file_path.exists():
        raise FileNotFoundError(f"Test file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for item in data:
        item["country"] = country

    return data


def _normalize(text: str) -> str:
    """Casefold and collapse whitespace for substring matching."""
    return " ".join(text.casefold().split())


def answer_in_context(
    answer: str,
    retrieved_docs: List[Dict[str, Any]],
) -> bool:
    """
    True if the reference answer appears verbatim in a retrieved doc.

    With the QA-pair KB this usually means a training record with the
    same answer was retrieved, so the model can copy the reference
    instead of answering from knowledge. Reporting the two groups
    separately shows how much of the score comes from that.
    """

    needle = _normalize(answer)
    if not needle:
        return False

    return any(
        needle in _normalize(doc["text"]) for doc in retrieved_docs
    )


def sample_key(sample: Dict[str, Any]) -> str:
    """Identify a test question across runs (data_id can repeat across
    countries, so the country is part of the key)."""

    return f"{sample.get('country')}:{sample.get('data_id')}"


def checkpoint_path(output_file: Optional[str]) -> Optional[Path]:
    """Partial-results file next to the output: <name>.partial.jsonl."""

    if not output_file:
        return None

    return Path(output_file).with_suffix(".partial.jsonl")


def start_checkpoint(path: Path, run_config: Dict[str, Any]) -> None:
    """Create a new checkpoint file holding only the run settings."""

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"config": run_config}) + "\n")


def load_checkpoint(
    path: Path,
    run_config: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """
    Read saved answers from a checkpoint file.

    Raises ValueError if the file was written with different settings
    (model, KB, top-k, countries, sample size), because mixing answers
    from two setups would silently corrupt the results. A half-written
    last line from a crash is dropped, and the file is rewritten so new
    answers append cleanly.
    """

    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().split("\n")

    try:
        saved_config = json.loads(lines[0])["config"]
    except (ValueError, KeyError, IndexError):
        raise ValueError(
            f"Checkpoint {path} has no readable header. "
            f"Delete it or rerun with --fresh."
        )

    if saved_config != run_config:
        raise ValueError(
            f"Checkpoint {path} was written with different settings:\n"
            f"  saved  : {saved_config}\n"
            f"  current: {run_config}\n"
            f"Use the same settings to resume, or rerun with --fresh "
            f"to discard it."
        )

    done: Dict[str, Dict[str, Any]] = {}
    for line in lines[1:]:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            break  # half-written line from a crash
        done[sample_key(record)] = record

    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"config": saved_config}) + "\n")
        for record in done.values():
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return done


def get_kb_config(kb_name: str) -> tuple:
    """Return (db_path, collection_name) for the named KB."""

    if kb_name == "country_pdf":
        return COUNTRY_KB_PATH, COUNTRY_KB_COLLECTION
    elif kb_name == "qa":
        return QA_KB_PATH, QA_KB_COLLECTION
    else:
        raise ValueError(
            f"Unknown KB '{kb_name}'. "
            f"Use 'country_pdf' or 'qa'."
        )


def run_evaluation(
    countries: List[str],
    kb_name: str = "country_pdf",
    sample_size: Optional[int] = DEFAULT_SAMPLE_SIZE,
    top_k: int = DEFAULT_TOP_K,
    bert_model: str = BERT_SCORE_MODEL,
    llm_model: str = FINETUNED_LLM_MODEL,
    output_file: Optional[str] = "evaluation_results.json",
    resume: bool = True,
    use_retrieval: bool = True,
    workers: int = 1,
    rag_prompt: str = "standard",
):
    """
    Run generation on test samples and calculate BERT-F1, BLEU, ROUGE-1.

    With use_retrieval=False the model answers from its own knowledge
    (no KB, no retrieved documents): the "no RAG" ablation.

    Answers are checkpointed to <output>.partial.jsonl as they are
    generated. Rerunning with the same settings resumes from there
    (resume=False starts over). The checkpoint is deleted once the
    final results file has been written with no failed questions.
    """

    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        logger.error(
            "bert-score is not installed. "
            "Install with: pip install bert-score"
        )
        return

    # 1. Initialize components
    logger.info(f"Using LLM: {llm_model}")
    retriever = None

    if use_retrieval:
        db_path, collection_name = get_kb_config(kb_name)

        logger.info(f"Using KB: {kb_name} ({db_path})")

        logger.info("Initializing Embedding Model...")
        embedding_model = EmbeddingModel()

        logger.info(f"Connecting to ChromaDB ({collection_name})...")
        vector_store = VectorStore(
            db_path=db_path,
            collection_name=collection_name,
        )

        doc_count = vector_store.count()
        logger.info(f"Connected to ChromaDB with {doc_count} documents.")

        if doc_count == 0:
            if kb_name == "country_pdf":
                logger.error(
                    "Country KB is empty! "
                    "Run 'python -m scripts.build_country_kb' first."
                )
            else:
                logger.error(
                    "QA-pair KB is empty! "
                    "Run 'python -m scripts.build_qa_kb' first."
                )
            return

        retriever = Retriever(
            vector_store=vector_store,
            embedding_model=embedding_model,
        )
    else:
        kb_name = "none"
        logger.info(
            "Retrieval disabled (no-RAG ablation): the model answers "
            "from its own knowledge."
        )

    # 2. Collect test samples
    all_samples: List[Dict[str, Any]] = []

    for country in countries:
        records = load_test_split(country)
        logger.info(
            f"Loaded {len(records)} test samples for {country}"
        )
        if sample_size and sample_size > 0:
            records = records[:sample_size]
            logger.info(
                f"Subsampled to {len(records)} "
                f"test samples for {country}"
            )
        all_samples.extend(records)

    logger.info(
        f"Total test samples to evaluate: {len(all_samples)}"
    )

    predictions: List[str] = []
    references: List[str] = []
    detailed_records: List[Dict[str, Any]] = []

    # Checkpoint: every generated answer is appended to a partial file
    # as soon as it exists, so a crash only loses the question in flight.
    partial_path = checkpoint_path(output_file)
    # Fingerprint of the system prompt in use: a checkpoint written with a
    # different prompt must not be resumed (answers would be mixed).
    prompt_text = (
        RAG_PROMPTS[rag_prompt] if use_retrieval else NO_RAG_SYSTEM_PROMPT
    )
    prompt_variant = rag_prompt if use_retrieval else "no-rag"
    prompt_sha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:12]
    run_config = {
        "knowledge_base": kb_name,
        "retrieval": use_retrieval,
        "prompt_variant": prompt_variant,
        "system_prompt_sha256": prompt_sha,
        "llm_model": llm_model,
        "top_k": top_k,
        "countries": list(countries),
        "sample_size": sample_size,
    }
    done: Dict[str, Dict[str, Any]] = {}
    ckpt = None

    if partial_path:
        if resume and partial_path.exists():
            try:
                done = load_checkpoint(partial_path, run_config)
            except ValueError as e:
                logger.error(str(e))
                return
            logger.info(
                f"Resuming: {len(done)} answers already saved in "
                f"{partial_path}"
            )
        else:
            if partial_path.exists():
                logger.info(
                    f"--fresh: discarding old checkpoint {partial_path}"
                )
            start_checkpoint(partial_path, run_config)
        ckpt = open(partial_path, "a", encoding="utf-8")

    failed = 0

    # One Generator per worker thread, because a Generator remembers why
    # its last answer ended (last_done_reason). Retrieval is serialized
    # behind a lock (it is fast); generation runs in parallel.
    local = threading.local()
    retrieve_lock = threading.Lock()

    def process(idx: int, sample: Dict[str, Any]):
        """Answer one question; returns (record, ok)."""

        query = (
            sample.get("question")
            or sample.get("input_query", "")
        )
        ground_truth = sample.get("answer", "")

        logger.info(
            f"[{idx}/{len(all_samples)}] "
            f"Query ({sample['country']}): {query[:70]}..."
        )

        ok = True
        truncated = False
        try:
            if not hasattr(local, "generator"):
                local.generator = Generator(
                    model_name=llm_model,
                    system_prompt=RAG_PROMPTS[rag_prompt],
                )
            generator = local.generator

            if use_retrieval:
                with retrieve_lock:
                    retrieved_docs = retriever.retrieve(
                        query, top_k=top_k
                    )
                generated_answer = generator.generate(
                    query, retrieved_docs
                )
            else:
                retrieved_docs = []
                generated_answer = (
                    generator.generate_without_retrieval(query)
                )
            # "length" = cut off at the max-new-tokens cap
            truncated = (
                getattr(generator, "last_done_reason", None)
                == "length"
            )
        except Exception as e:
            logger.error(
                f"Error generating answer for query "
                f"'{query}': {e}"
            )
            generated_answer = ""
            retrieved_docs = []
            ok = False

        # Build source info (support both PDF and QA sources)
        retrieved_sources = []
        for doc in retrieved_docs:
            meta = doc["metadata"]
            source = meta.get(
                "source_file",
                meta.get("source_answer_url", ""),
            )
            retrieved_sources.append(source)

        record = {
            "data_id": sample.get("data_id"),
            "country": sample.get("country"),
            "query": query,
            "ground_truth": ground_truth,
            "generated_answer": generated_answer,
            "retrieved_sources": retrieved_sources,
            "answer_in_context": answer_in_context(
                ground_truth, retrieved_docs
            ),
            "truncated": truncated,
        }
        return record, ok

    # 3. Generate answers. Questions not already in the checkpoint go to
    # a thread pool; results come back in the original question order, so
    # the checkpoint, output order and resume behave the same for any
    # number of workers.
    pending = [
        (idx, sample)
        for idx, sample in enumerate(all_samples, 1)
        if sample_key(sample) not in done
    ]
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        results = pool.map(lambda args: process(*args), pending)

        for sample in all_samples:
            key = sample_key(sample)

            if key in done:
                record = done[key]
            else:
                record, ok = next(results)
                if not ok:
                    failed += 1
                elif ckpt is not None:
                    # A failed question is NOT checkpointed, so a rerun
                    # retries it instead of reusing an empty answer.
                    ckpt.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    ckpt.flush()

            predictions.append(record["generated_answer"])
            references.append(record["ground_truth"])
            detailed_records.append(record)
    finally:
        # Don't wait for queued questions if we are interrupted; the
        # checkpoint already holds everything that was completed in order.
        pool.shutdown(wait=False, cancel_futures=True)
        if ckpt is not None:
            ckpt.close()

    if failed:
        logger.warning(
            f"{failed} question(s) failed and were scored as empty "
            f"answers. Rerun the same command to retry only those."
        )

    # 4. Calculate BERTScore
    logger.info(
        f"Computing BERTScore using model: {bert_model}..."
    )
    # bert_score crashes on an empty string with transformers 5
    # (BertTokenizer has no build_inputs_with_special_tokens). An empty
    # answer (failed or blank generation) or empty reference gets 0.0,
    # and only the remaining pairs go to BERTScore.
    p_scores = [0.0] * len(predictions)
    r_scores = [0.0] * len(predictions)
    f1_scores = [0.0] * len(predictions)

    scorable = [
        i for i, (pred, ref) in enumerate(zip(predictions, references))
        if pred.strip() and ref.strip()
    ]
    skipped = len(predictions) - len(scorable)
    if skipped:
        logger.warning(
            f"{skipped} pair(s) have an empty answer or reference and "
            f"are scored 0.0 for BERTScore."
        )

    if scorable:
        P, R, F1 = bert_score_fn(
            cands=[predictions[i] for i in scorable],
            refs=[references[i] for i in scorable],
            model_type=bert_model,
            verbose=True,
        )
        for pos, i in enumerate(scorable):
            p_scores[i] = float(P[pos])
            r_scores[i] = float(R[pos])
            f1_scores[i] = float(F1[pos])

    for i, item in enumerate(detailed_records):
        item["bert_precision"] = float(p_scores[i])
        item["bert_recall"] = float(r_scores[i])
        item["bert_f1"] = float(f1_scores[i])

    mean_f1 = float(np.mean(f1_scores))
    mean_p = float(np.mean(p_scores))
    mean_r = float(np.mean(r_scores))

    # 4b. Lexical metrics (ROUGE-1 F1 and sentence BLEU, 0-1 scale)
    logger.info("Computing ROUGE-1 and BLEU...")
    for item in detailed_records:
        item["rouge1_f1"] = rouge1_f1(
            item["generated_answer"], item["ground_truth"]
        )
        item["bleu"] = sentence_bleu(
            item["generated_answer"], item["ground_truth"]
        )

    mean_rouge1 = float(
        np.mean([item["rouge1_f1"] for item in detailed_records])
    )
    mean_bleu = float(
        np.mean([item["bleu"] for item in detailed_records])
    )

    # 5. Breakdown by country
    country_f1: Dict[str, List[float]] = {}
    country_rouge1: Dict[str, List[float]] = {}
    country_bleu: Dict[str, List[float]] = {}
    for item in detailed_records:
        c = item["country"]
        country_f1.setdefault(c, []).append(item["bert_f1"])
        country_rouge1.setdefault(c, []).append(item["rouge1_f1"])
        country_bleu.setdefault(c, []).append(item["bleu"])

    # 6. Breakdown by whether the reference answer was retrieved
    overlap_f1: Dict[str, List[float]] = {
        "answer_in_context": [],
        "answer_not_in_context": [],
    }
    for item in detailed_records:
        key = (
            "answer_in_context"
            if item["answer_in_context"]
            else "answer_not_in_context"
        )
        overlap_f1[key].append(item["bert_f1"])

    print("\n" + "=" * 60)
    print("                 EVALUATION RESULTS")
    print("=" * 60)
    print(f"Knowledge Base          : {kb_name}")
    print(f"LLM Model               : {llm_model}")
    print(f"Total Evaluated Samples : {len(all_samples)}")
    print(f"BERTScore Model         : {bert_model}")
    print(f"Mean BERT Precision     : {mean_p:.4f}")
    print(f"Mean BERT Recall        : {mean_r:.4f}")
    print(f"Mean BERT F1 Score      : {mean_f1:.4f}")
    print(f"Mean ROUGE-1 F1         : {mean_rouge1:.4f}")
    print(f"Mean BLEU               : {mean_bleu:.4f}")
    n_truncated = sum(1 for i in detailed_records if i.get("truncated"))
    print(f"Answers cut at token cap: {n_truncated}")
    print("-" * 60)
    print(
        f"  {'Per-country':<14}{'BERT-F1':>9}{'BLEU':>9}"
        f"{'ROUGE-1':>9}{'n':>8}"
    )
    for country, scores in country_f1.items():
        print(
            f"  - {country.capitalize():<12}"
            f"{np.mean(scores):>9.4f}"
            f"{np.mean(country_bleu[country]):>9.4f}"
            f"{np.mean(country_rouge1[country]):>9.4f}"
            f"{len(scores):>8}"
        )
    print("-" * 60)
    if use_retrieval:
        print("BERT-F1 by whether the reference answer was retrieved:")
        for label, scores in overlap_f1.items():
            mean = f"{np.mean(scores):.4f}" if scores else "   n/a"
            print(f"  - {label:<22}: {mean} (n={len(scores)})")
    else:
        print("No retrieval: the answer_in_context split does not apply.")
    print("=" * 60)

    # 7. Save results to disk
    if output_file:
        out_path = Path(output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result_payload = {
            "config": {
                "knowledge_base": kb_name,
                "retrieval": use_retrieval,
                "prompt_variant": prompt_variant,
                "system_prompt_sha256": prompt_sha,
                "llm_model": llm_model,
                "bert_model": bert_model,
                "top_k": top_k,
            },
            "summary": {
                "total_samples": len(all_samples),
                "mean_precision": mean_p,
                "mean_recall": mean_r,
                "mean_f1": mean_f1,
                "mean_rouge1_f1": mean_rouge1,
                "mean_bleu": mean_bleu,
                "truncated_answers": n_truncated,
                "country_f1": {
                    k: float(np.mean(v))
                    for k, v in country_f1.items()
                },
                "country_rouge1_f1": {
                    k: float(np.mean(v))
                    for k, v in country_rouge1.items()
                },
                "country_bleu": {
                    k: float(np.mean(v))
                    for k, v in country_bleu.items()
                },
                "overlap_f1": {
                    k: {
                        "mean_f1": (
                            float(np.mean(v)) if v else None
                        ),
                        "n": len(v),
                    }
                    for k, v in overlap_f1.items()
                },
            },
            "samples": detailed_records,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                result_payload, f, ensure_ascii=False, indent=2
            )
        logger.info(
            f"Detailed evaluation saved to {out_path.resolve()}"
        )

        # The results are safely on disk; drop the checkpoint, unless
        # some questions failed (keep it so a rerun retries only those).
        if partial_path and partial_path.exists() and not failed:
            partial_path.unlink()
            logger.info(f"Removed checkpoint {partial_path}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Nativ RAG performance on test datasets "
            "and compute BERT-F1, ROUGE-1 and BLEU."
        )
    )
    parser.add_argument(
        "--country",
        choices=["all"] + SUPPORTED_COUNTRIES,
        default="all",
        help="Country dataset to evaluate on (default: all)",
    )
    parser.add_argument(
        "--kb",
        choices=["country_pdf", "qa"],
        default="country_pdf",
        help=(
            "Knowledge base to use: "
            "'country_pdf' (PDF-based, default) or "
            "'qa' (QA train-based)"
        ),
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help=(
            f"Samples to evaluate per country "
            f"(default: {DEFAULT_SAMPLE_SIZE}, use 0 for all)"
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Documents to retrieve per query (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--bert-model",
        type=str,
        default=BERT_SCORE_MODEL,
        help=f"BERTScore model (default: {BERT_SCORE_MODEL})",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help=(
            "Ollama model name. Defaults to the fine-tuned model "
            f"('{FINETUNED_LLM_MODEL}') if installed, otherwise "
            f"the base model ('{BASE_LLM_MODEL}')."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Path to save evaluation output JSON (default: "
            "evaluation_results/<kb>_<model>.json, so runs with "
            "different models do not overwrite each other)"
        ),
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Questions sent to Ollama at the same time (default: 1). "
            "On a GPU, 4-8 gives a large speedup; start Ollama with "
            "OLLAMA_NUM_PARALLEL set to at least this value, or the "
            "extra requests just queue."
        ),
    )
    parser.add_argument(
        "--rag-prompt",
        choices=sorted(RAG_PROMPTS),
        default="standard",
        help=(
            "System prompt for RAG runs: 'standard' (the one the "
            "fine-tuned model was trained on) or 'no-language-list' "
            "(same text without the 'English, Hindi, or Bengali' list, "
            "which makes base llama3.2 answer English questions in "
            "Bengali). Non-standard prompts get their own default "
            "output file name."
        ),
    )
    parser.add_argument(
        "--no-rag",
        action="store_true",
        help=(
            "Ablation: answer from the model alone, with no knowledge "
            "base and no retrieved documents. Output defaults to "
            "evaluation_results/norag_<model>.json"
        ),
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help=(
            "Ignore and overwrite an existing checkpoint "
            "(<output>.partial.jsonl) instead of resuming from it"
        ),
    )

    args = parser.parse_args()

    countries = (
        SUPPORTED_COUNTRIES
        if args.country == "all"
        else [args.country]
    )
    sample_limit = (
        None if args.sample_size == 0 else args.sample_size
    )

    # Fine-tuned model if installed, otherwise the base model.
    # Pass --llm-model llama3.2 explicitly for a baseline run.
    if args.llm_model:
        llm_model = args.llm_model
    else:
        llm_model = resolve_model(FINETUNED_LLM_MODEL)

    prefix = "norag" if args.no_rag else args.kb
    suffix = (
        ""
        if args.no_rag or args.rag_prompt == "standard"
        else f"_{args.rag_prompt}"
    )
    output_file = args.output or str(
        EVALUATION_RESULTS_DIR
        / f"{prefix}_{llm_model.replace(':', '-')}{suffix}.json"
    )

    run_evaluation(
        countries=countries,
        kb_name=args.kb,
        sample_size=sample_limit,
        top_k=args.top_k,
        bert_model=args.bert_model,
        llm_model=llm_model,
        output_file=output_file,
        resume=not args.fresh,
        use_retrieval=not args.no_rag,
        workers=args.workers,
        rag_prompt=args.rag_prompt,
    )


if __name__ == "__main__":
    main()
