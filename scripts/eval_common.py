"""
Shared scoring logic for the email-extraction eval.

Single source of truth used by every evaluator (OpenAI API, Together API, and
the local Llama 3.1 8B notebook) so that base-8B and fine-tuned-8B are scored
identically — no measurement skew between baseline and post-FT runs.

Metrics produced by compute_metrics():
    - json_valid_rate     : fraction of outputs that parse as a JSON object
    - exact_match_rate    : fraction where all 5 fields match
    - field_accuracy      : per-field match rate
    - avg/total i/o tokens: for the cost analysis
"""

import json

# The same system prompt is used for training, baseline, and FT eval. Keeping it
# identical across all three is what prevents train/serve skew.
SYSTEM_PROMPT = (
    "You extract structured data from customer support emails. "
    "Return only a single valid JSON object with fields: "
    "customer_name (string or null), product (string), "
    "issue_category (one of: billing, technical, account, feature_request, other), "
    "urgency (one of: low, medium, high, critical), "
    "summary (one short sentence). No extra text."
)

FIELDS = ["customer_name", "product", "issue_category", "urgency", "summary"]


def safe_json_parse(s):
    """Parse a model output into a JSON object.

    Robust to the things a local 8B model does that the APIs usually don't:
    markdown ```json fences, and a leading/trailing sentence around the object.
    We strip fences, then slice from the first '{' to the last '}'.

    Returns (obj, True) on success or (None, False) on failure.
    """
    s = (s or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        s = s.rsplit("```", 1)[0].strip()
        if s.startswith("json"):
            s = s[4:].strip()
    # Slice out the first {...} block — tolerates preamble/trailing chatter.
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        s = s[start:end + 1]
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None, False
    # Must be a JSON *object*, not a list/number/string.
    if not isinstance(obj, dict):
        return None, False
    return obj, True


def field_match(predicted, expected, field):
    """True if the predicted value for `field` matches the expected value.

    Matching is field-aware:
      - summary       : >=40% overlap of meaningful (>3 char) words (paraphrase-tolerant)
      - customer_name : expected first name appears in prediction (null==null)
      - others        : case-insensitive exact string match
    """
    if field == "summary":
        if not isinstance(predicted, str) or not isinstance(expected, str):
            return False
        p = {w.lower().strip(".,!?") for w in predicted.split() if len(w) > 3}
        e = {w.lower().strip(".,!?") for w in expected.split() if len(w) > 3}
        if not p or not e:
            return False
        return len(p & e) / max(len(e), 1) >= 0.4
    if field == "customer_name":
        if predicted is None and expected is None:
            return True
        if predicted is None or expected is None:
            return False
        return expected.split()[0].lower() in predicted.lower() if predicted else False
    if predicted is None:
        return False
    return str(predicted).strip().lower() == str(expected).strip().lower()


def score_example(raw_output, expected):
    """Score one model output against the expected JSON.

    Returns a per-example dict with the parsed prediction, validity, the
    per-field match map, and the exact-match flag.
    """
    predicted, valid = safe_json_parse(raw_output)
    per_field = {}
    all_match = True
    for f in FIELDS:
        ok = valid and field_match(predicted.get(f) if predicted else None, expected[f], f)
        per_field[f] = ok
        if not ok:
            all_match = False
    return {
        "predicted": predicted,
        "valid_json": valid,
        "exact_match": bool(valid and all_match),
        "field_match": per_field,
    }


def compute_metrics(model_name, details):
    """Aggregate per-example results (from score_example, plus i/o tokens) into
    the final metrics dict written to results/*.json.

    Each item in `details` is expected to carry: valid_json, exact_match,
    field_match, and optionally input_tokens / output_tokens.
    """
    n = len(details)
    if n == 0:
        raise ValueError("no eval examples to score")

    json_valid = sum(1 for d in details if d.get("valid_json"))
    exact_match = sum(1 for d in details if d.get("exact_match"))
    field_correct = {f: sum(1 for d in details if d.get("field_match", {}).get(f)) for f in FIELDS}
    total_in = sum(d.get("input_tokens", 0) for d in details)
    total_out = sum(d.get("output_tokens", 0) for d in details)

    return {
        "model": model_name,
        "n_examples": n,
        "json_valid_rate": round(json_valid / n, 4),
        "exact_match_rate": round(exact_match / n, 4),
        "field_accuracy": {f: round(field_correct[f] / n, 4) for f in FIELDS},
        "avg_input_tokens": round(total_in / n, 1),
        "avg_output_tokens": round(total_out / n, 1),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "details": details,
    }


def load_eval(path):
    """Load eval.jsonl → list of {email, expected} dicts."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def print_summary(metrics):
    """Console summary, identical format across all evaluators."""
    print("=" * 60)
    print(f"Model: {metrics['model']}")
    print(f"Examples:         {metrics['n_examples']}")
    print(f"JSON valid:       {metrics['json_valid_rate'] * 100:.1f}%")
    print(f"Exact match:      {metrics['exact_match_rate'] * 100:.1f}%")
    print("Field accuracy:")
    for f in FIELDS:
        print(f"  {f:20s} {metrics['field_accuracy'][f] * 100:.1f}%")
    print(f"Avg I/O tokens:   {metrics['avg_input_tokens']} / {metrics['avg_output_tokens']}")
