"""
Compare the evaluation runs side by side, with every parameter we have.

Reads the run JSONs written by scripts.evaluate (the 2x2 design: fine-tuned vs
base model, with vs without retrieval) and writes, to evaluation_results/:

    comparison.md    Markdown (all tables + notes)
    comparison.csv   the same tables stacked, each under a "Table N" title row
    comparison.tex   LaTeX tables (needs booktabs and graphicx)
    comparison.json  the same tables as structured data

Tables:
    1  Runs compared (model, retrieval, prompt, knowledge base, ...)
    2  Overall scores, all five metrics
    3  Scores by country, all five metrics, with a 95% CI for BERT-F1
    4  Score distribution (mean with CI, std, median, quartiles, min, max)
    5  Retrieval split: reference answer in the retrieved documents or not
    6  Output behaviour: length, token-cap hits, language of the answer
    7  Language mismatches (question script -> answer script)
    8  Paired differences between runs, overall, all metrics
    9  Paired differences by country, all metrics
    10 Per-question winner among the four runs

The questions are the same in every run, so differences are computed per
question and confidence intervals come from a bootstrap over questions. They
cover which questions were sampled, not run-to-run randomness from
temperature 0.3 (one run per cell).

Runs whose file is missing are skipped.

Usage:
    python -m scripts.compare_runs
    python -m scripts.compare_runs --bootstrap 5000
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import EVALUATION_RESULTS_DIR, SUPPORTED_COUNTRIES

# (label, file name inside evaluation_results/)
RUNS = [
    ("Fine-tuned + RAG", "qa_nativrag-finetuned.json"),
    # The base model is run with the 'no-language-list' RAG prompt: with the
    # standard prompt it answers English questions in Bengali (see README).
    ("Base + RAG", "qa_llama3.2_no-language-list.json"),
    ("Fine-tuned, no RAG", "norag_nativrag-finetuned.json"),
    ("Base, no RAG", "norag_llama3.2.json"),
]

# (name, run A, run B): the difference reported is A - B
CONTRASTS = [
    ("Fine-tuning effect, with RAG", "Fine-tuned + RAG", "Base + RAG"),
    ("Fine-tuning effect, no RAG", "Fine-tuned, no RAG", "Base, no RAG"),
    ("RAG effect, fine-tuned model", "Fine-tuned + RAG", "Fine-tuned, no RAG"),
    ("RAG effect, base model", "Base + RAG", "Base, no RAG"),
]

METRICS = [
    ("bert_precision", "BERT-P"),
    ("bert_recall", "BERT-R"),
    ("bert_f1", "BERT-F1"),
    ("bleu", "BLEU"),
    ("rouge1_f1", "ROUGE-1"),
]

LANGUAGE = {"bangladesh": "English", "india": "Hindi", "qatar": "English"}

# Recorded here because the run files only store the Ollama model name.
MODEL_DETAIL = {
    "llama3.2": (
        "Ollama llama3.2 (Llama-3.2-3B-Instruct, Q4_K_M, stock chat template)"
    ),
    "nativrag-finetuned": (
        "Llama-3.2-3B-Instruct + LoRA (r=64), merged, GGUF Q8_0, "
        "training-format chat template"
    ),
}

SCOPES = [("Overall", None)] + [
    (c.capitalize(), c) for c in SUPPORTED_COUNTRIES
]


# ── Small helpers (also imported by scripts.build_output_comparison) ──


def _key(sample: Dict[str, Any]) -> str:
    return f"{sample['country']}:{sample['data_id']}"


def writing_system(text: str) -> str:
    """Rough language check by script: 'bengali', 'hindi' (Devanagari) or
    'latin'. Enough to tell English from Hindi/Bengali answers; it is not a
    language detector."""

    bengali = sum(1 for ch in text if "\u0980" <= ch <= "\u09ff")
    hindi = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")
    if bengali > len(text) / 4:
        return "bengali"
    if hindi > len(text) / 4:
        return "hindi"
    return "latin"


def language_match_rate(samples) -> float:
    """Share of answers written in the same script as the question."""

    ok = sum(
        1 for s in samples
        if writing_system(s["query"]) == writing_system(s["generated_answer"])
    )
    return ok / len(samples) if samples else float("nan")


def load_runs(directory: Path):
    """Return ({label: {key: sample}}, {label: config}) for existing runs."""

    runs, configs = {}, {}
    for label, name in RUNS:
        path = directory / name
        if not path.exists():
            print(f"skipping '{label}': {path.name} not found")
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        runs[label] = {_key(s): s for s in data["samples"]}
        configs[label] = {**data["config"], "_file": name}
    return runs, configs


def pick(by_key: Dict[str, Dict[str, Any]], country: Optional[str]):
    return [
        s for s in by_key.values()
        if country is None or s["country"] == country
    ]


def vals(samples, metric: str) -> np.ndarray:
    return np.array([s[metric] for s in samples], dtype=float)


def fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}"


def pct(n: int, total: int) -> str:
    return f"{100 * n / total:.1f}%" if total else "n/a"


def n_pct(n: int, total: int) -> str:
    return f"{n} ({pct(n, total)})"


def ci_str(lo: float, hi: float) -> str:
    return f"[{lo:.4f}, {hi:.4f}]"


def boot_ci_mean(v: np.ndarray, n_boot: int, rng) -> np.ndarray:
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    return np.percentile(v[idx].mean(axis=1), [2.5, 97.5])


def paired_block(a, b, country, n_boot: int, rng):
    """
    Differences A - B over the questions both runs answered (optionally one
    country): mean and paired bootstrap 95% CI for every metric, plus how
    often A / B has the higher BERT-F1. One set of resamples is shared by the
    metrics.
    """

    keys = [
        k for k in a
        if k in b and (country is None or a[k]["country"] == country)
    ]
    n = len(keys)
    idx = rng.integers(0, n, size=(n_boot, n))
    out: Dict[str, Any] = {"n": n, "metrics": {}}
    for m, _ in METRICS:
        d = np.array([a[k][m] - b[k][m] for k in keys])
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        out["metrics"][m] = (float(d.mean()), float(lo), float(hi))
    f = np.array([a[k]["bert_f1"] - b[k]["bert_f1"] for k in keys])
    out["a_better"] = int((f > 0).sum())
    out["b_better"] = int((f < 0).sum())
    out["tied"] = int((f == 0).sum())
    return out


def fmt_diff(mean: float, lo: float, hi: float) -> str:
    star = "*" if (lo > 0 or hi < 0) else ""
    return f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]{star}"


# ── Tables ────────────────────────────────────────────────────────


def table(tid, title, description, header, rows, text_cols=1):
    return {
        "id": tid,
        "title": title,
        "description": description,
        "header": header,
        "rows": rows,
        "text_cols": text_cols,  # leading columns left-aligned in LaTeX
    }


def standard_prompt_fingerprint() -> str:
    from src.generator import SYSTEM_PROMPT

    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]


def build_tables(runs, configs, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    labels = list(runs)
    mnames = [n for _, n in METRICS]
    tables: List[Dict[str, Any]] = []

    # 1. Runs compared
    rows = []
    for label in labels:
        c = configs[label]
        retrieval = bool(c.get("retrieval", True))
        variant = c.get("prompt_variant") or (
            "standard" if retrieval else "no-rag"
        )
        fingerprint = c.get("system_prompt_sha256")
        if not fingerprint:
            fingerprint = f"{standard_prompt_fingerprint()} (†)"
        rows.append([
            label,
            MODEL_DETAIL.get(c["llm_model"], c["llm_model"]),
            "yes" if retrieval else "no",
            variant,
            c["knowledge_base"] if retrieval else "-",
            str(c.get("top_k")) if retrieval else "-",
            str(len(runs[label])),
            c["_file"],
            fingerprint,
        ])
    tables.append(table(
        1, "Runs compared",
        "What each run used. Every run: temperature 0.3, at most 512 new "
        "tokens, the same 6,180 test questions, the same scoring. † = the "
        "run file predates the prompt fingerprint; shown is the fingerprint "
        "of the current standard prompt, which is byte-identical to the one "
        "this run used (verified against the commit it ran at).",
        ["Run", "Model", "Retrieval", "Prompt", "Knowledge base", "top-k",
         "Questions", "Run file", "Prompt fingerprint"],
        rows, text_cols=9,
    ))

    # 2. Overall scores
    tables.append(table(
        2, "Overall scores, all metrics",
        "Mean over all test questions. Scores are 0-1; higher is better.",
        ["Run", "N"] + mnames,
        [
            [label, str(len(runs[label]))]
            + [fmt(vals(list(runs[label].values()), m).mean())
               for m, _ in METRICS]
            for label in labels
        ],
    ))

    # 3. Scores by country
    rows = []
    for label in labels:
        for _, country in SCOPES[1:]:
            s = pick(runs[label], country)
            lo, hi = boot_ci_mean(vals(s, "bert_f1"), n_boot, rng)
            rows.append(
                [label, country.capitalize(), LANGUAGE[country], str(len(s))]
                + [fmt(vals(s, m).mean()) for m, _ in METRICS]
                + [ci_str(lo, hi)]
            )
    tables.append(table(
        3, "Scores by country, all metrics",
        "Mean over the questions of each country. The last column is a "
        "bootstrap 95% confidence interval for the mean BERT-F1.",
        ["Run", "Country", "Language", "N"] + mnames + ["BERT-F1 95% CI"],
        rows, text_cols=3,
    ))

    # 4. Distribution
    rows = []
    for label in labels:
        s = list(runs[label].values())
        for m, name in METRICS:
            v = vals(s, m)
            lo, hi = boot_ci_mean(v, n_boot, rng)
            q25, med, q75 = np.percentile(v, [25, 50, 75])
            rows.append([
                label, name, fmt(v.mean()), ci_str(lo, hi), fmt(v.std()),
                fmt(med), fmt(q25), fmt(q75), fmt(v.min()), fmt(v.max()),
            ])
    tables.append(table(
        4, "Score distribution, overall",
        "Per-question scores over all test questions: mean with a bootstrap "
        "95% CI, standard deviation, median, quartiles, minimum and maximum.",
        ["Run", "Metric", "Mean", "95% CI of mean", "Std", "Median", "P25",
         "P75", "Min", "Max"],
        rows, text_cols=2,
    ))

    # 5. Retrieval split (runs that use retrieval)
    rows = []
    for label in labels:
        if not configs[label].get("retrieval", True):
            continue
        for scope, country in SCOPES:
            s = pick(runs[label], country)
            for flag, text in ((True, "yes"), (False, "no")):
                g = [x for x in s if bool(x["answer_in_context"]) == flag]
                rows.append(
                    [label, scope, text, str(len(g)), pct(len(g), len(s))]
                    + ([fmt(vals(g, m).mean()) for m, _ in METRICS]
                       if g else ["n/a"] * len(METRICS))
                )
    tables.append(table(
        5, "Retrieval split: was the reference answer in the retrieved documents?",
        "Runs with retrieval only. 'yes' = the reference answer text appears "
        "verbatim in one of the 5 retrieved documents, so the model can copy "
        "it; scores in that group are much higher.",
        ["Run", "Scope", "Reference in retrieved docs", "N",
         "Share of questions"] + mnames,
        rows, text_cols=3,
    ))

    # 6. Output behaviour
    rows = []
    for label in labels:
        for scope, country in SCOPES:
            s = pick(runs[label], country)
            n = len(s)
            ans = np.array([len(x["generated_answer"]) for x in s])
            ref = np.array([len(x["ground_truth"]) for x in s])
            same = sum(
                1 for x in s
                if writing_system(x["query"])
                == writing_system(x["generated_answer"])
            )
            capped = sum(1 for x in s if x.get("truncated"))
            empty = sum(1 for x in s if not x["generated_answer"].strip())
            rows.append([
                label, scope, str(n), str(empty), n_pct(capped, n),
                pct(same, n), str(n - same), f"{ans.mean():.0f}",
                f"{np.median(ans):.0f}", f"{np.median(ref):.0f}",
                f"{np.median(ans) / np.median(ref):.1f}x",
            ])
    tables.append(table(
        6, "Output behaviour: length, token cap and language",
        "Lengths are in characters. 'Median answer / reference' is the ratio "
        "of the two medians. 'Same language' = the answer is written in the "
        "same script (Latin, Devanagari or Bengali) as the question.",
        ["Run", "Scope", "N", "Empty", "Cut at 512-token cap",
         "Same language as question", "Wrong-language answers",
         "Mean answer chars", "Median answer chars",
         "Median reference chars", "Median answer / reference"],
        rows, text_cols=2,
    ))

    # 7. Language mismatches
    rows = []
    for label in labels:
        s = list(runs[label].values())
        c = Counter(
            (writing_system(x["query"]), writing_system(x["generated_answer"]))
            for x in s
        )
        mism = sorted(
            ((q, a, n) for (q, a), n in c.items() if q != a),
            key=lambda t: -t[2],
        )
        if not mism:
            rows.append([label, "-", "-", "0", "0.0%"])
        for q, a, n in mism:
            rows.append([label, q, a, str(n), pct(n, len(s))])
    tables.append(table(
        7, "Language mismatches: question script -> answer script",
        "Answers whose script differs from the question's, all test questions. "
        "Scripts: latin (English), hindi (Devanagari), bengali.",
        ["Run", "Question script", "Answer script", "Answers",
         "Share of the run's answers"],
        rows, text_cols=3,
    ))

    # 8 and 9. Paired differences
    dhead = [f"\u0394 {n}" for n in mnames]
    rows8, rows9 = [], []
    for name, la, lb in CONTRASTS:
        if la not in runs or lb not in runs:
            continue
        for scope, country in SCOPES:
            blk = paired_block(runs[la], runs[lb], country, n_boot, rng)
            cells = [fmt_diff(*blk["metrics"][m]) for m, _ in METRICS]
            better = [
                n_pct(blk["a_better"], blk["n"]),
                n_pct(blk["b_better"], blk["n"]),
                n_pct(blk["tied"], blk["n"]),
            ]
            if country is None:
                rows8.append([name, la, lb, str(blk["n"])] + cells + better)
            else:
                rows9.append(
                    [name, scope, str(blk["n"])] + cells + better
                )
    tables.append(table(
        8, "Paired differences between runs, overall, all metrics",
        "A minus B over the same questions, with a paired bootstrap 95% CI in "
        "brackets; * = the interval excludes 0. The last three columns count "
        "questions where A, B or neither has the higher BERT-F1.",
        ["Contrast (A - B)", "A", "B", "N"] + dhead
        + ["A better (BERT-F1)", "B better (BERT-F1)", "Tied"],
        rows8, text_cols=3,
    ))
    tables.append(table(
        9, "Paired differences by country, all metrics",
        "As table 8, within each country.",
        ["Contrast (A - B)", "Country", "N"] + dhead
        + ["A better (BERT-F1)", "B better (BERT-F1)", "Tied"],
        rows9, text_cols=2,
    ))

    # 10. Winner per question
    rows = []
    for scope, country in SCOPES:
        keys = [
            k for k in runs[labels[0]]
            if all(k in runs[lab] for lab in labels)
            and (country is None or runs[labels[0]][k]["country"] == country)
        ]
        wins = Counter()
        for k in keys:
            best = max(runs[lab][k]["bert_f1"] for lab in labels)
            for lab in labels:
                if runs[lab][k]["bert_f1"] == best:
                    wins[lab] += 1
        rows.append(
            [scope, str(len(keys))]
            + [n_pct(wins[lab], len(keys)) for lab in labels]
        )
    tables.append(table(
        10, "Per-question winner among the four runs (highest BERT-F1)",
        "Number of questions on which each run has the highest BERT-F1 of the "
        "four. Exact ties count for every tied run, so shares can add up to "
        "slightly more than 100%.",
        ["Scope", "Questions"] + labels, rows, text_cols=1,
    ))
    return tables


def build_notes(n_boot: int, seed: int) -> List[str]:
    return [
        "Scores are on a 0-1 scale, higher is better. BERT-P/R/F1 use "
        "bert-base-multilingual-cased; BLEU is sentence-level (sacreBLEU, "
        "smoothed) and ROUGE-1 is F1, both with Unicode-aware tokenization "
        "(so Hindi is handled), each averaged over questions.",
        f"Confidence intervals are bootstrap 95% intervals over test "
        f"questions ({n_boot} resamples, seed {seed}); differences use a "
        "paired bootstrap. They cover which questions were sampled, not "
        "run-to-run randomness from temperature 0.3: there is one run per "
        "cell.",
        "In paired tables the difference is A minus B and * marks an "
        "interval that excludes 0.",
        "Same language = the answer is written in the same script as the "
        "question (Latin, Devanagari or Bengali); it is a script check, not "
        "a language detector.",
        "'Cut at 512-token cap' counts answers that reached the 512 new-token "
        "limit; the limit is the same for every run.",
        "The runs differ by more than the weights: the fine-tuned model uses "
        "the standard RAG prompt it was trained on, base + RAG uses the "
        "'no-language-list' variant (with the standard prompt it answered "
        "English questions in Bengali), and the base model is Q4_K_M with "
        "Ollama's stock template while the fine-tuned model is Q8_0 with the "
        "training-format template. Part of the fine-tuning effect is answer "
        "style (brevity) and language discipline, not only knowledge.",
        "Fine-tuned + RAG was generated sequentially on an RTX 3080 Ti; the "
        "other three runs on an RTX A4000 with 8 parallel requests. The "
        "pipeline logic is the same; hardware does not change the scores "
        "beyond sampling randomness.",
    ]


# ── Rendering ─────────────────────────────────────────────────────


def md_cell(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def render_markdown(tables, notes) -> str:
    out = [
        "# Comparison of the four approaches",
        "",
        "Fine-tuned vs base `llama3.2`, with vs without retrieval, on the same "
        "6,180 test questions (Bangladesh, India, Qatar). Everything below is "
        "computed from the run files in this folder.",
        "",
        "## Contents",
        "",
    ]
    for t in tables:
        out.append(f"{t['id']}. {t['title']}")
    for t in tables:
        out += [
            "",
            f"## Table {t['id']}. {t['title']}",
            "",
            t["description"],
            "",
            "| " + " | ".join(md_cell(h) for h in t["header"]) + " |",
            "|" + "|".join("---" for _ in t["header"]) + "|",
        ]
        out += [
            "| " + " | ".join(md_cell(c) for c in r) + " |"
            for r in t["rows"]
        ]
    out += ["", "## Notes", ""]
    out += [f"{i}. {n}" for i, n in enumerate(notes, 1)]
    return "\n".join(out) + "\n"


def render_csv(tables, notes, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        for t in tables:
            w.writerow([f"Table {t['id']}", t["title"]])
            w.writerow(["", t["description"]])
            w.writerow(t["header"])
            w.writerows(t["rows"])
            w.writerow([])
        w.writerow(["Notes"])
        for i, n in enumerate(notes, 1):
            w.writerow([i, n])


TEX_SPECIAL = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def tex_cell(s: str) -> str:
    text = "".join(TEX_SPECIAL.get(ch, ch) for ch in str(s))
    return (
        text.replace("\u0394", r"$\Delta$")
        .replace("*", r"$^{*}$")
        .replace("\u2020", r"$\dagger$")
        .replace("\u2192", r"$\rightarrow$")
    )


def render_latex(tables, notes) -> str:
    out = [
        "% Comparison tables. Needs: booktabs, graphicx (\\resizebox).",
        "% Each table is scaled to the text width. Regenerate with:",
        "%   python -m scripts.compare_runs",
        "",
    ]
    for t in tables:
        k = len(t["header"])
        colspec = "l" * t["text_cols"] + "r" * (k - t["text_cols"])
        out += [
            "\\begin{table*}[t]",
            "\\centering\\footnotesize",
            "\\resizebox{\\textwidth}{!}{%",
            f"\\begin{{tabular}}{{{colspec}}}",
            "\\toprule",
            " & ".join(tex_cell(h) for h in t["header"]) + " \\\\",
            "\\midrule",
        ]
        out += [
            " & ".join(tex_cell(c) for c in r) + " \\\\" for r in t["rows"]
        ]
        out += [
            "\\bottomrule",
            "\\end{tabular}}",
            f"\\caption{{{tex_cell(t['title'])}. {tex_cell(t['description'])}}}",
            f"\\label{{tab:cmp-{t['id']}}}",
            "\\end{table*}",
            "",
        ]
    out += ["% Notes", "%"]
    out += [f"% {i}. {n}" for i, n in enumerate(notes, 1)]
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=EVALUATION_RESULTS_DIR)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    runs, configs = load_runs(args.dir)
    if len(runs) < 2:
        parser.error("Need at least two run files to compare.")

    tables = build_tables(runs, configs, args.bootstrap, args.seed)
    notes = build_notes(args.bootstrap, args.seed)

    out = args.dir / "comparison"
    Path(f"{out}.md").write_text(
        render_markdown(tables, notes), encoding="utf-8"
    )
    render_csv(tables, notes, Path(f"{out}.csv"))
    Path(f"{out}.tex").write_text(render_latex(tables, notes), encoding="utf-8")
    with open(f"{out}.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "runs": {l: configs[l] for l in runs},
                "bootstrap": {"resamples": args.bootstrap, "seed": args.seed},
                "tables": [
                    {k: t[k] for k in ("id", "title", "description", "header", "rows")}
                    for t in tables
                ],
                "notes": notes,
            },
            f, ensure_ascii=False, indent=2,
        )

    print(f"{len(tables)} tables for {len(runs)} runs")
    print(f"Wrote {out}.md / .csv / .tex / .json")


if __name__ == "__main__":
    main()
