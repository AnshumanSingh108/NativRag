"""
Side-by-side output comparison of the four approaches on a few test examples.

For each country (Qatar, India, Bangladesh) a fixed number of test questions
is drawn at random (seeded, so the choice is reproducible and not hand-picked)
and, for each question, the reference answer is shown next to the answer of
each approach with that answer's metric scores:

    Fine-tuned + RAG | Base + RAG | Fine-tuned, no RAG | Base, no RAG

With the defaults that is 3 countries x 5 examples x 4 approaches = 60
comparisons. The scores are copied from the per-question scores stored in the
run files (scripts.evaluate), not recomputed. Writes to evaluation_results/:

    output_comparison.json            full texts, scores, summary, flat rows
    output_comparison.csv             the 60 comparisons as a flat table
    output_comparison.md              Markdown tables
    output_comparison.tex             standalone LaTeX document (XeLaTeX)
    output_comparison_tables.tex      the same tables without the preamble

Long answers are shortened in the .md and .tex tables (--max-chars); the JSON
and CSV always hold the full text.

Usage:
    python -m scripts.build_output_comparison
    python -m scripts.build_output_comparison --per-country 5 --seed 42
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_DIR, EVALUATION_RESULTS_DIR
from scripts.compare_runs import RUNS, _key, writing_system

# Order requested for the report
COUNTRY_ORDER = ["qatar", "india", "bangladesh"]
COUNTRY_LABEL = {
    "qatar": "Qatar (English)",
    "india": "India (Hindi)",
    "bangladesh": "Bangladesh (English)",
}

METRICS = [
    ("bert_precision", "BERT-P"),
    ("bert_recall", "BERT-R"),
    ("bert_f1", "BERT-F1"),
    ("bleu", "BLEU"),
    ("rouge1_f1", "ROUGE-1"),
]


# ── Loading and selection ─────────────────────────────────────────


def load_runs() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Return ({label: {key: sample}}, {label: run config}); all four required."""

    samples, configs = {}, {}
    for label, name in RUNS:
        path = EVALUATION_RESULTS_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"Missing run file for '{label}': {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        samples[label] = {_key(s): s for s in data["samples"]}
        configs[label] = data["config"]
    return samples, configs


def load_test_metadata() -> Dict[str, Dict[str, Any]]:
    """{country:data_id: test.json record}, for the category field."""

    meta = {}
    for country in COUNTRY_ORDER:
        with open(
            DATA_DIR / country / "test.json", "r", encoding="utf-8"
        ) as f:
            for rec in json.load(f):
                meta[f"{country}:{rec['data_id']}"] = rec
    return meta


def select_examples(
    samples: Dict[str, Dict[str, Any]], per_country: int, seed: int
) -> List[str]:
    """
    Pick `per_country` question keys per country at random.

    The universe is the questions present in all four runs, in the order of
    the first run. Each country has its own seeded generator, so the pick for
    one country does not depend on the others. Picked questions are listed in
    test-file order.
    """

    first = next(iter(samples.values()))
    common = [k for k in first if all(k in s for s in samples.values())]
    chosen: List[str] = []
    for country in COUNTRY_ORDER:
        pool = [k for k in common if k.startswith(f"{country}:")]
        rng = random.Random(f"{seed}:{country}")
        idx = sorted(rng.sample(range(len(pool)), per_country))
        chosen.extend(pool[i] for i in idx)
    return chosen


# ── Building the records ──────────────────────────────────────────


def mean_metrics(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    return {
        m: sum(r[m] for r in rows) / len(rows) for m, _ in METRICS
    } if rows else {}


def build(per_country: int, seed: int) -> Dict[str, Any]:
    samples, configs = load_runs()
    meta = load_test_metadata()
    keys = select_examples(samples, per_country, seed)
    labels = [label for label, _ in RUNS]

    examples: List[Dict[str, Any]] = []
    counters = {c: 0 for c in COUNTRY_ORDER}
    for key in keys:
        country = key.split(":", 1)[0]
        counters[country] += 1
        base = samples[labels[0]][key]
        record = {
            "example_id": f"{country}-{counters[country]}",
            "country": country,
            "data_id": base["data_id"],
            "category": meta[key].get("category"),
            "question": base["query"],
            "reference_answer": base["ground_truth"],
            "approaches": [],
        }
        for label in labels:
            s = samples[label][key]
            assert s["ground_truth"] == base["ground_truth"], key
            retrieval = bool(configs[label].get("retrieval", True))
            entry = {
                "approach": label,
                "answer": s["generated_answer"],
                "answer_chars": len(s["generated_answer"]),
                "capped_at_token_limit": bool(s.get("truncated")),
                "same_language_as_question": (
                    writing_system(base["query"])
                    == writing_system(s["generated_answer"])
                ),
                "reference_in_retrieved_docs": (
                    bool(s["answer_in_context"]) if retrieval else None
                ),
            }
            for m, _ in METRICS:
                entry[m] = s[m]
            record["approaches"].append(entry)
        examples.append(record)

    # Flat list: one row per (example, approach)
    comparisons = [
        {
            "example_id": ex["example_id"],
            "country": ex["country"],
            "data_id": ex["data_id"],
            "category": ex["category"],
            "question": ex["question"],
            "reference_answer": ex["reference_answer"],
            **a,
        }
        for ex in examples
        for a in ex["approaches"]
    ]

    # Means over the examples, and over the whole test set for context
    summary = {"examples_all": {}, "examples_by_country": {}, "full_test_set": {}}
    for label in labels:
        rows = [a for ex in examples for a in ex["approaches"] if a["approach"] == label]
        summary["examples_all"][label] = mean_metrics(rows)
        summary["full_test_set"][label] = mean_metrics(list(samples[label].values()))
        for c in COUNTRY_ORDER:
            summary["examples_by_country"].setdefault(c, {})[label] = mean_metrics(
                [a for ex in examples if ex["country"] == c
                 for a in ex["approaches"] if a["approach"] == label]
            )

    return {
        "meta": {
            "description": (
                "Output comparison of four approaches against the reference "
                "answers on randomly selected test questions."
            ),
            "selection": (
                f"{per_country} questions per country drawn at random with "
                f"seed {seed} (Python random.Random('<seed>:<country>')) from "
                "the test questions present in all four runs; not hand-picked "
                "and not re-drawn."
            ),
            "n_countries": len(COUNTRY_ORDER),
            "per_country": per_country,
            "seed": seed,
            "n_examples": len(examples),
            "n_comparisons": len(comparisons),
            "metrics": [m for m, _ in METRICS],
            "scores_note": (
                "Per-question scores copied from the run files; BERT-P/R/F1 "
                "use bert-base-multilingual-cased; BLEU and ROUGE-1 are on a "
                "0-1 scale with Unicode-aware tokenization."
            ),
            "approaches": [
                {
                    "approach": label,
                    "run_file": name,
                    "llm_model": configs[label]["llm_model"],
                    "retrieval": bool(configs[label].get("retrieval", True)),
                    "prompt_variant": configs[label].get("prompt_variant"),
                }
                for label, name in RUNS
            ],
            "caveat": (
                f"{len(examples)} examples illustrate behaviour; they are not "
                "a statistical sample. Compare the 'examples' and "
                "'full_test_set' rows of the summary to see how typical they "
                "are. Base + RAG uses the 'no-language-list' prompt."
            ),
        },
        "summary": summary,
        "examples": examples,
        "comparisons": comparisons,
    }


# ── Rendering ─────────────────────────────────────────────────────


def shorten(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars].rstrip()} … [+{len(text) - max_chars} chars]"


def flags(a: Dict[str, Any]) -> str:
    out = []
    if a["capped_at_token_limit"]:
        out.append("cut at 512-token cap")
    if not a["same_language_as_question"]:
        out.append("different language from question")
    if a["reference_in_retrieved_docs"]:
        out.append("reference was in retrieved docs")
    return "; ".join(out)


def md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def fmt(x: float) -> str:
    return f"{x:.4f}"


def render_markdown(data: Dict[str, Any], max_chars: int) -> str:
    meta = data["meta"]
    lines = [
        "# Output comparison: four approaches against the reference answers",
        "",
        f"{meta['n_examples']} test questions ({meta['per_country']} each for "
        "Qatar, India and Bangladesh) x 4 approaches = "
        f"{meta['n_comparisons']} comparisons. " + meta["selection"],
        "",
        meta["caveat"],
        "",
        f"Answers are shortened to {max_chars} characters in this file "
        "(`… [+N chars]` marks the cut); the JSON and CSV hold the full text. "
        "Scores are 0-1; higher is better.",
        "",
        "## Summary: mean scores",
        "",
        "Means over these examples, next to the means over all 6,180 test "
        "questions for context.",
        "",
    ]
    header = ["Approach", "Scope"] + [n for _, n in METRICS]
    lines += ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for label in [a["approach"] for a in meta["approaches"]]:
        for scope, key in (
            (f"{meta['n_examples']} examples", "examples_all"),
            ("full test set", "full_test_set"),
        ):
            m = data["summary"][key][label]
            lines.append(
                "| " + " | ".join([label, scope] + [fmt(m[k]) for k, _ in METRICS]) + " |"
            )

    for country in COUNTRY_ORDER:
        lines += ["", f"## {COUNTRY_LABEL[country]}", ""]
        for ex in [e for e in data["examples"] if e["country"] == country]:
            lines += [
                f"### Example {ex['example_id']}  (data_id `{ex['data_id']}`, "
                f"category: {ex['category']})",
                "",
                f"**Question:** {md_cell(ex['question'])}",
                "",
            ]
            head = ["Approach", "Output"] + [n for _, n in METRICS] + ["Notes"]
            lines += [
                "| " + " | ".join(head) + " |",
                "|" + "|".join("---" for _ in head) + "|",
                "| **Reference answer** | "
                + md_cell(shorten(ex["reference_answer"], max_chars))
                + " |" + " — |" * len(METRICS) + " |",
            ]
            for a in ex["approaches"]:
                lines.append(
                    "| "
                    + " | ".join(
                        [f"**{a['approach']}**", md_cell(shorten(a["answer"], max_chars))]
                        + [fmt(a[m]) for m, _ in METRICS]
                        + [flags(a)]
                    )
                    + " |"
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_csv(data: Dict[str, Any], path: Path) -> None:
    cols = (
        ["example_id", "country", "data_id", "category", "question",
         "reference_answer", "approach", "answer"]
        + [m for m, _ in METRICS]
        + ["capped_at_token_limit", "same_language_as_question",
           "reference_in_retrieved_docs", "answer_chars"]
    )
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(data["comparisons"])


# LaTeX -----------------------------------------------------------

TEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


JOINERS = "\u200c\u200d"  # ZWNJ / ZWJ: used inside Hindi conjuncts, keep them


def tex_escape(text: str) -> str:
    text = text.replace("\r", "").replace("\n", " ")
    text = "".join(
        ch for ch in text if ch == " " or ch in JOINERS or ch.isprintable()
    )
    return "".join(TEX_SPECIAL.get(ch, ch) for ch in text)


def _script_of(ch: str) -> str:
    """'devanagari', 'bengali', 'neutral' (spaces, joiners) or 'latin'."""

    if "\u0900" <= ch <= "\u097f":
        return "devanagari"
    if "\u0980" <= ch <= "\u09ff":
        return "bengali"
    if ch.isspace() or ch in JOINERS:
        return "neutral"
    return "latin"


def tex_text(text: str) -> str:
    """
    Escape for LaTeX and wrap Devanagari / Bengali runs in the font switches
    defined in the preamble (\\devanagarifont, \\bengalifont). Only those two
    scripts switch font; everything else (Latin letters, digits, punctuation)
    stays in the main font, because the Noto Devanagari/Bengali fonts do not
    reliably contain Latin glyphs. Spaces and joiners stay with the run before
    them.
    """

    runs: List[List[str]] = []  # [script, text]
    current = "latin"
    for ch in text:
        s = _script_of(ch)
        target = current if s == "neutral" else s
        if runs and runs[-1][0] == target:
            runs[-1][1] += ch
        else:
            runs.append([target, ch])
        current = target
    out = []
    for script, chunk in runs:
        escaped = tex_escape(chunk)
        if script == "devanagari":
            out.append("{\\devanagarifont " + escaped + "}")
        elif script == "bengali":
            out.append("{\\bengalifont " + escaped + "}")
        else:
            out.append(escaped)
    return "".join(out)


TEX_PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[landscape,margin=1.5cm]{geometry}
\usepackage{fontspec}   % compile with XeLaTeX (or LuaLaTeX)
\usepackage{longtable,booktabs,array}
% Hindi and Bengali need fonts that cover the scripts. Noto fonts are used here;
% install them or replace the font names with any installed font that covers
% Devanagari / Bengali.
\newfontfamily\devanagarifont[Script=Devanagari]{Noto Serif Devanagari}
\newfontfamily\bengalifont[Script=Bengali]{Noto Serif Bengali}
\sloppy
\setlength{\parindent}{0pt}
\setlength{\LTpre}{4pt}
\setlength{\LTpost}{10pt}
\begin{document}
"""


def render_latex_body(data: Dict[str, Any], max_chars: int) -> str:
    meta = data["meta"]
    labels = [a["approach"] for a in meta["approaches"]]
    out = [
        "% Output comparison tables. Needs: fontspec, longtable, booktabs, array,",
        "% \\devanagarifont and \\bengalifont (see the preamble of",
        "% output_comparison.tex). Compile with XeLaTeX.",
        "\\section*{Output comparison: four approaches against the reference answers}",
        tex_escape(
            f"{meta['n_examples']} test questions ({meta['per_country']} each for "
            f"Qatar, India and Bangladesh) x 4 approaches = {meta['n_comparisons']} "
            "comparisons. " + meta["selection"]
        ) + "\\par\\smallskip",
        tex_escape(meta["caveat"]) + "\\par\\smallskip",
        tex_escape(
            f"Answers are shortened to {max_chars} characters here; the JSON and CSV "
            "hold the full text. Scores are 0--1, higher is better."
        ) + "\\par\\medskip",
        "\\subsection*{Summary: mean scores}",
        "\\begin{longtable}{@{}p{4.4cm} p{3.2cm} " + "r " * len(METRICS) + "@{}}",
        "\\toprule",
        "Approach & Scope & " + " & ".join(n for _, n in METRICS) + " \\\\",
        "\\midrule\\endhead",
    ]
    for label in labels:
        for scope, key in (
            (f"{meta['n_examples']} examples", "examples_all"),
            ("full test set", "full_test_set"),
        ):
            m = data["summary"][key][label]
            out.append(
                f"{tex_escape(label)} & {tex_escape(scope)} & "
                + " & ".join(fmt(m[k]) for k, _ in METRICS)
                + " \\\\"
            )
    out += ["\\bottomrule", "\\end{longtable}", ""]

    colspec = "@{}p{2.7cm} p{11.6cm} " + "r " * len(METRICS) + "p{3.0cm}@{}"
    for country in COUNTRY_ORDER:
        out.append(f"\\subsection*{{{tex_escape(COUNTRY_LABEL[country])}}}")
        for ex in [e for e in data["examples"] if e["country"] == country]:
            out += [
                f"\\textbf{{Example {tex_escape(ex['example_id'])}}} "
                f"(data\\_id \\texttt{{{tex_escape(ex['data_id'])}}}, "
                f"category: {tex_escape(str(ex['category']))})\\par\\smallskip",
                f"\\textbf{{Question:}} {tex_text(ex['question'])}\\par\\smallskip",
                f"\\begin{{longtable}}{{{colspec}}}",
                "\\toprule",
                "Approach & Output & "
                + " & ".join(n for _, n in METRICS) + " & Notes \\\\",
                "\\midrule\\endhead",
                "\\textbf{Reference answer} & "
                + tex_text(shorten(ex["reference_answer"], max_chars))
                + " & " + " & ".join("--" for _ in METRICS) + " & \\\\",
                "\\midrule",
            ]
            for a in ex["approaches"]:
                out.append(
                    f"\\textbf{{{tex_escape(a['approach'])}}} & "
                    + tex_text(shorten(a["answer"], max_chars))
                    + " & " + " & ".join(fmt(a[m]) for m, _ in METRICS)
                    + f" & {tex_escape(flags(a))} \\\\"
                )
            out += ["\\bottomrule", "\\end{longtable}", ""]
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-country", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-chars", type=int, default=500)
    parser.add_argument("--name", default="output_comparison")
    parser.add_argument("--out-dir", type=Path, default=EVALUATION_RESULTS_DIR)
    args = parser.parse_args()

    data = build(args.per_country, args.seed)
    stem = args.out_dir / args.name

    with open(f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    render_csv(data, Path(f"{stem}.csv"))
    Path(f"{stem}.md").write_text(
        render_markdown(data, args.max_chars), encoding="utf-8"
    )
    body = render_latex_body(data, args.max_chars)
    Path(f"{stem}_tables.tex").write_text(body, encoding="utf-8")
    Path(f"{stem}.tex").write_text(
        TEX_PREAMBLE + body + "\\end{document}\n", encoding="utf-8"
    )

    print(
        f"{data['meta']['n_examples']} examples x 4 approaches = "
        f"{data['meta']['n_comparisons']} comparisons (seed {args.seed})"
    )
    print(f"Wrote {stem}.json / .csv / .md / .tex / _tables.tex")


if __name__ == "__main__":
    main()
