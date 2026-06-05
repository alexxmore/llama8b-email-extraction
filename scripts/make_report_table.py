"""
Render the README comparison table from results/*.json.

Usage (after bringing the Colab outputs back into results/):
    python scripts/make_report_table.py

Prints a Markdown table over whichever of these exist:
    results/baseline_llama8b.json     (base 8B)
    results/finetuned_llama8b.json    (fine-tuned 8B)
    results/baseline_together_70b.json(reference)
    results/baseline_metrics.json     (gpt-4o-mini reference)
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "results"

# (file, display label) in the row order we want.
ROWS = [
    ("baseline_llama8b.json",      "Llama 3.1 8B - base"),
    ("finetuned_llama8b.json",     "Llama 3.1 8B - QLoRA FT"),
    ("baseline_together_70b.json", "Llama 3.3 70B (reference)"),
    ("baseline_metrics.json",      "gpt-4o-mini (reference)"),
]

FIELDS = ["customer_name", "product", "issue_category", "urgency", "summary"]


def pct(x):
    return f"{x * 100:.1f}%"


def main():
    header = (
        "| Model | json_valid | exact_match | name | product | category | "
        "urgency | summary | in_tok | out_tok |"
    )
    sep = "|" + "---|" * 10
    print(header)
    print(sep)

    for fname, label in ROWS:
        p = RESULTS / fname
        if not p.exists():
            print(f"| {label} | _-- not run yet --_ |  |  |  |  |  |  |  |  |")
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        fa = m["field_accuracy"]
        print(
            f"| {label} | {pct(m['json_valid_rate'])} | "
            f"**{pct(m['exact_match_rate'])}** | "
            + " | ".join(pct(fa[f]) for f in FIELDS)
            + f" | {m['avg_input_tokens']} | {m['avg_output_tokens']} |"
        )

    # Lift line if both 8B rows are present.
    base_p = RESULTS / "baseline_llama8b.json"
    ft_p = RESULTS / "finetuned_llama8b.json"
    if base_p.exists() and ft_p.exists():
        b = json.loads(base_p.read_text(encoding="utf-8"))
        f = json.loads(ft_p.read_text(encoding="utf-8"))
        print("\n**Lift (FT - base), percentage points:**")
        print(f"- exact_match: {(f['exact_match_rate'] - b['exact_match_rate']) * 100:+.1f} pp")
        for fld in FIELDS:
            d = (f["field_accuracy"][fld] - b["field_accuracy"][fld]) * 100
            print(f"- {fld}: {d:+.1f} pp")


if __name__ == "__main__":
    main()
