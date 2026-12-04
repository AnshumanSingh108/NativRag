"""
Compare evaluation runs side by side.

Reads the run JSONs written by scripts.evaluate (the 2x2 design: fine-tuned
vs base model, with vs without retrieval) and writes, to evaluation_results/:
    comparison.md / comparison.csv / comparison.tex

Table 1: overall BERT-F1, BLEU, ROUGE-1 and per-country BERT-F1 per run.
Table 2: paired differences between runs for the four contrasts that matter.
The questions are the same in every run, so each difference is computed per
question and a 95% confidence interval comes from a paired bootstrap over
questions. An interval that excludes 0 means the difference is larger than
the sampling noise of the test set (it does not capture run-to-run
randomness from temperature 0.3, which is one run per cell).

Runs whose file is missing are skipped.

Usage:
    python -m scripts.compare_runs
    python -m scripts.compare_runs --bootstrap 5000
"""

import argparse
import csv
import json
import sys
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

METRICS = [("bert_f1", "BERT-F1"), ("bleu", "BLEU"), ("rouge1_f1", "ROUGE-1")]


def _key(sample: Dict[str, Any]) -> str:
    return f"{sample['country']}:{sample['data_id']}"


def writing_system(text: str) -> str:
    """Rough language check by script: 'bengali', 'hindi' (Devanagari) or
    'latin'. Enough to tell English from Hindi/Bengali answers; it is not a
    language detector."""

    bengali = sum(1 for ch in text if "ঀ" <= ch <= "৿")
    hindi = sum(1 for ch in text if "ऀ" <= ch <= "ॿ")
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


def load_runs(directory: Path) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Return {label: {question key: sample}} for the runs that exist."""

    runs = {}
    for label, name in RUNS:
        path = directory / name
        if not path.exists():
            print(f"skipping '{label}': {path.name} not found")
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        runs[label] = {_key(s): s for s in data["samples"]}
    return runs


def mean_of(samples, metric: str, country: Optional[str] = None) -> float:
    vals = [
        s[metric] for s in samples
        if country is None or s["country"] == country
    ]
    return float(np.mean(vals)) if vals else float("nan")


def paired_diff(
    a: Dict[str, Dict[str, Any]],
    b: Dict[str, Dict[str, Any]],
    metric: str,
    country: Optional[str],
    n_boot: int,
    rng: np.random.Generator,
):
    """Mean of (A - B) over shared questions with a paired bootstrap 95% CI."""

    keys = [
        k for k in a
        if k in b and (country is None or a[k]["country"] == country)
    ]
    d = np.array([a[k][metric] - b[k][metric] for k in keys])
    if len(d) == 0:
        return None
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), len(d)


def fmt_diff(res) -> str:
    if res is None:
        return "n/a"
    mean, lo, hi, _ = res
    star = "*" if (lo > 0 or hi < 0) else ""
    return f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]{star}"


def build(runs, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)

    t1_header = (
        ["Run", "N"]
        + [name for _, name in METRICS]
        + [f"BERT-F1 {c.capitalize()}" for c in SUPPORTED_COUNTRIES]
        + ["Capped", "Same language"]
    )
    t1 = []
    for label, by_key in runs.items():
        samples = list(by_key.values())
        t1.append(
            [label, str(len(samples))]
            + [f"{mean_of(samples, m):.4f}" for m, _ in METRICS]
            + [
                f"{mean_of(samples, 'bert_f1', c):.4f}"
                for c in SUPPORTED_COUNTRIES
            ]
            + [
                str(sum(1 for s in samples if s.get("truncated"))),
                f"{100 * language_match_rate(samples):.1f}%",
            ]
        )

    t2_header = (
        ["Contrast (A - B)", "A", "B", "N"]
        + [f"Δ {name}" for _, name in METRICS]
        + [f"Δ BERT-F1 {c.capitalize()}" for c in SUPPORTED_COUNTRIES]
    )
    t2 = []
    for name, la, lb in CONTRASTS:
        if la not in runs or lb not in runs:
            continue
        a, b = runs[la], runs[lb]
        overall = [
            paired_diff(a, b, m, None, n_boot, rng) for m, _ in METRICS
        ]
        by_country = [
            paired_diff(a, b, "bert_f1", c, n_boot, rng)
            for c in SUPPORTED_COUNTRIES
        ]
        t2.append(
            [name, la, lb, str(overall[0][3] if overall[0] else 0)]
            + [fmt_diff(r) for r in overall + by_country]
        )

    return t1_header, t1, t2_header, t2


def to_markdown(header: List[str], rows: List[List[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def to_latex(header, rows, caption: str, label: str) -> str:
    def esc(s: str) -> str:
        return (
            s.replace("_", r"\_").replace("%", r"\%").replace("Δ", r"$\Delta$")
            .replace("*", r"$^{*}$")
        )

    cols = "l" + "r" * (len(header) - 1)
    body = "\n".join(
        " & ".join(esc(c) for c in r) + r" \\" for r in rows
    )
    return (
        "\\begin{table*}[t]\n\\centering\\small\n"
        f"\\begin{{tabular}}{{{cols}}}\n\\hline\n"
        + " & ".join(esc(h) for h in header)
        + " \\\\\n\\hline\n"
        + body
        + "\n\\hline\n\\end{tabular}\n"
        f"\\caption{{{esc(caption)}}}\n\\label{{{label}}}\n"
        "\\end{table*}\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=EVALUATION_RESULTS_DIR)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    runs = load_runs(args.dir)
    if len(runs) < 2:
        parser.error("Need at least two run files to compare.")

    t1_h, t1, t2_h, t2 = build(runs, args.bootstrap, args.seed)

    note = (
        "Differences are A - B over the same questions; brackets are paired "
        f"bootstrap 95% CIs ({args.bootstrap} resamples); * = interval "
        "excludes 0. 'Capped' = answers cut at the 512-token cap. "
        "'Same language' = share of answers written in the same script "
        "(Latin / Devanagari / Bengali) as the question."
    )
    md = (
        "## Runs side by side\n\n"
        f"{to_markdown(t1_h, t1)}\n\n"
        "## Paired differences\n\n"
        f"{to_markdown(t2_h, t2)}\n\n{note}\n"
    )
    out = args.dir / "comparison"
    Path(f"{out}.md").write_text(md, encoding="utf-8")

    with open(f"{out}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(t1_h)
        w.writerows(t1)
        w.writerow([])
        w.writerow(t2_h)
        w.writerows(t2)

    tex = to_latex(t1_h, t1, "Fine-tuned vs base model, with and without retrieval.", "tab:runs")
    tex += "\n" + to_latex(t2_h, t2, note, "tab:contrasts")
    Path(f"{out}.tex").write_text(tex, encoding="utf-8")

    print(md)
    print(f"Wrote {out}.md / .csv / .tex")


if __name__ == "__main__":
    main()
