"""Compare matched request types and preserve separate run summaries."""
import csv
import math
from pathlib import Path
from statistics import median

DATA = Path(__file__).with_name("measurements.csv")
SHORT = {"one", "two", "three"}
REQUIRED = ("run", "request", "prompt_tokens", "cached_tokens", "output_tokens",
            "decode_tok_s", "elapsed_s")


def load(path=DATA):
    with path.open(newline="", encoding="utf8") as stream:
        reader = csv.DictReader(stream)
        missing_columns = [k for k in REQUIRED if k not in (reader.fieldnames or [])]
        if missing_columns:
            raise ValueError("Missing columns: " + ", ".join(missing_columns))
        rows = list(reader)
    for row in rows:
        missing = [k for k in REQUIRED if row.get(k) in (None, "")]
        if missing:
            raise ValueError("Missing fields: " + ", ".join(missing))
        try:
            tokens = [int(row[k]) for k in ("prompt_tokens", "cached_tokens", "output_tokens")]
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid token count") from exc
        if any(value < 0 for value in tokens):
            raise ValueError("Invalid token count")
        for field in ("decode_tok_s", "elapsed_s"):
            try:
                value = float(row[field])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {field}") from exc
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Non-finite or non-positive timing")
        for field, allow_zero in (("prefill_tok_s", False), ("free_vram_after_mib", True)):
            if field not in row or row[field] in (None, ""):
                continue
            try:
                value = float(row[field])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {field}") from exc
            if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
                raise ValueError(f"Invalid {field}")
    if len({(r["run"], r["request"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate run/request pair")
    return rows


def summarize(rows, runs):
    if not runs:
        raise ValueError("At least one run is required")
    if len({(r["run"], r["request"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate run/request pair")
    selected = [r for r in rows if r["run"] in runs and r["request"] in SHORT]
    for run in runs:
        if {r["request"] for r in selected if r["run"] == run} != SHORT:
            raise ValueError("Incomplete short-request group")
    if any(tuple(int(r[k]) for k in ("prompt_tokens", "cached_tokens", "output_tokens"))
           != (588, 0, 128) for r in selected):
        raise ValueError("Unmatched token counts")
    decode = [float(r["decode_tok_s"]) for r in selected]
    elapsed = [float(r["elapsed_s"]) for r in selected]
    if not all(math.isfinite(v) and v > 0 for v in decode + elapsed):
        raise ValueError("Non-finite or non-positive timing")
    return len(selected), median(decode), median(elapsed)


if __name__ == "__main__":
    rows = load()
    print("Run                     n   decode tok/s   elapsed s")
    for group in [("baseline",), ("tuned",), ("baseline2",), ("baseline", "baseline2")]:
        count, rate, seconds = summarize(rows, group)
        print(f"{'+'.join(group):22} {count:2} {rate:14.2f} {seconds:11.3f}")
    for row in rows:
        if row["request"] == "limit":
            print(row["run"], row["prompt_tokens"], "tokens, identifier recalled:",
                  row["identifier_recalled"])
