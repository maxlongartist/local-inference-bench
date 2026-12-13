"""Compare matched request types and preserve separate run summaries."""
import csv
from pathlib import Path
from statistics import median

DATA = Path(__file__).with_name("measurements.csv")
SHORT = {"one", "two", "three"}


def load(path=DATA):
    with path.open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    if len({(r["run"], r["request"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate run/request pair")
    return rows


def summarize(rows, runs):
    selected = [r for r in rows if r["run"] in runs and r["request"] in SHORT]
    for run in runs:
        if {r["request"] for r in selected if r["run"] == run} != SHORT:
            raise ValueError("Incomplete short-request group")
    if any(tuple(int(r[k]) for k in ("prompt_tokens", "cached_tokens", "output_tokens"))
           != (588, 0, 128) for r in selected):
        raise ValueError("Unmatched token counts")
    return (len(selected), median(float(r["decode_tok_s"]) for r in selected),
            median(float(r["elapsed_s"]) for r in selected))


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
