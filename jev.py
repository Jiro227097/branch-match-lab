"""Experimental Jev comparison on synthetic referrals or accepted pairs.

Dry run is the default. Real requests require --live, an explicit limit, and
TYPESAFE_API_KEY. There is no network call in the ordinary linkage experiment.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import time

from match import Record, audit_pairs, normalize, review_pairs

QUESTION = (
    "Do these records refer to the same physical branch? Allow script, spelling, "
    "abbreviation and formatting differences. Separate branches of the same chain "
    "are distinct. Treat missing values as unknown. A shared switchboard alone "
    "does not establish identity."
)
FIELDS = ("name", "address", "phone")
DEFAULT_MODEL = "jev-latest"


def request_body(pair, model):
    # Never send the local score, candidate rank, identifiers or gold label.
    state = {}
    for side in ("query", "candidate"):
        state[side] = {k: pair[side][k] for k in FIELDS}
        if not all(isinstance(v, str) for v in state[side].values()):
            raise ValueError("Unexpected field type")
    return {"model": model, "state": state,
            "questions": {"same_branch": {"type": "noul", "instructions": QUESTION}}}


def unique_keys(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Ambiguous JSON response")
    return obj


def decode(raw):
    data = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or not isinstance(data.get("model"), str) or not data["model"].strip():
        raise ValueError("Missing resolved model")
    answers = data.get("answers")
    if not isinstance(answers, dict) or set(answers) != {"same_branch"}:
        raise ValueError("Expected one answer")
    answer = answers["same_branch"]
    if not isinstance(answer, dict) or answer.get("type") != "noul":
        raise ValueError("Incorrect answer type")
    p = answer.get("noul")
    if type(p) not in (float, int) or not 0 <= p <= 1 or not math.isfinite(p):
        raise ValueError("Invalid probability")
    usage = data.get("usage")
    keys = ("input_tokens", "output_tokens")
    if not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] < 0 for k in keys):
        raise ValueError("Invalid usage")
    return data["model"], p, {k: usage[k] for k in keys}


def send(body, api_key):
    """One attempt. No redirects or automatic retries of potentially billable work."""
    con = http.client.HTTPSConnection("api.typesafe.ai", timeout=25)
    try:
        con.request("POST", "/v1/systemone", body=body,
                    headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key})
        response = con.getresponse()
        if response.status != 200:
            raise RuntimeError(f"TypeSafe returned HTTP {response.status}")
        raw = response.read(65537)
        if len(raw) > 65536:
            raise ValueError("Unexpected response size")
        return decode(raw)
    finally:
        con.close()


def score(rows, key):
    """Score only this selected review queue. Do not auto-merge any records."""
    values = [(r[key], r["truth"]) for r in rows]
    if not values or any(type(y) is not bool or type(p) not in (float, int)
                         or not 0 <= p <= 1 for p, y in values):
        raise ValueError("Invalid scored queue")
    return {
        "pairs": len(values),
        "brier": sum((p - y) ** 2 for p, y in values) / len(values),
        "positive_at_095": sum(p >= 0.95 for p, y in values),
        "false_positive_at_095": sum(p >= 0.95 and not y for p, y in values),
        "negative_at_005": sum(p <= 0.05 for p, y in values),
        "false_negative_at_005": sum(p <= 0.05 and y for p, y in values),
        "uncertain": sum(0.05 < p < 0.95 for p, y in values),
    }


def audit_metrics(rows, flag):
    """Counterfactual referrals on the identical queue. Never change a saved link."""
    decisions = [(bool(flag(row)), row["truth"]) for row in rows]
    return {
        "flagged": sum(x for x, _ in decisions),
        "wrong_links_flagged": sum(x and not y for x, y in decisions),
        "correct_links_flagged": sum(x and y for x, y in decisions),
        "wrong_links_left": sum(not x and not y for x, y in decisions),
    }


def summarize(rows, queue, prices):
    # The audit population is already accepted by the local policy. The review
    # population has no prior decision, so a wrong auto-link rate is undefined.
    if not rows or len({r["pair_id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicated sample")
    if len({r["model"] for r in rows}) != 1:
        raise ValueError("Mixed models")
    elapsed = sorted(r["elapsed_s"] for r in rows)
    if not all(math.isfinite(v) and v >= 0 for v in elapsed):
        raise ValueError("Invalid latency")
    tokens = [sum(r["usage"][name] for r in rows)
              for name in ("input_tokens", "output_tokens")]
    estimate = None
    if prices[0] is not None:
        estimate = sum(n * p for n, p in zip(tokens, prices, strict=True)) / 1_000_000
    result = dict(type="complete", model=rows[0]["model"], queue=queue,
                  local=score(rows, "local"), jev=score(rows, "jev"),
                  input_tokens=tokens[0], output_tokens=tokens[1],
                  mean_s=sum(elapsed) / len(rows), p95_s=elapsed[math.ceil(.95*len(rows))-1],
                  estimated_usd=estimate)
    if queue != "review":
        result["same_pairs"] = {
            "jev_below_050": audit_metrics(rows, lambda r: r["jev"] < .5),
            "no_address_agreement": audit_metrics(rows, lambda r: not r["addresses_match"]),
            "local_below_095": audit_metrics(rows, lambda r: r["local"] < .95),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Make potentially billable TypeSafe requests")
    parser.add_argument("--limit", type=int, help="Maximum requests, 1 to 50. Required for live runs.")
    parser.add_argument("--split", choices=["validation", "test", "stress"], default="test")
    parser.add_argument("--queue", choices=["review", "uniform", "score", "address"],
                        default="review", help="Review queue or audit of the original auto-links")
    parser.add_argument("--seed", type=int, default=3007, help="Tie-breaking for auto-link audits")
    parser.add_argument("--input-per-million", type=float, help="USD per million input tokens")
    parser.add_argument("--output-per-million", type=float, help="USD per million output tokens")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=Path("jev-run.jsonl"))
    args = parser.parse_args()
    if args.live and args.limit is None:
        parser.error("Specify --limit for a live run")
    n = 5 if args.limit is None else args.limit
    if not 1 <= n <= 50 or not args.model.strip():
        parser.error("Supply a model and limit 1..50")
    prices = (args.input_per_million, args.output_per_million)
    if prices != (None, None) and not all(
        p is not None and math.isfinite(p) and p >= 0 for p in prices
    ):
        parser.error("Supply both nonnegative finite token rates, or neither")
    if args.queue == "review":
        pairs = list(review_pairs(split=args.split, limit=n))
    else:
        pairs = list(audit_pairs(args.split, n, args.queue, args.seed))
        if len(pairs) != n:
            raise ValueError("Insufficient auto-links for the requested audit")
    if not 1 <= len(pairs) <= n or len({r["pair_id"] for r in pairs}) != len(pairs):
        raise ValueError("Missing, duplicate or excess pairs")
    bodies = [json.dumps(request_body(r, args.model), ensure_ascii=False, sort_keys=True,
                         allow_nan=False).encode("utf-8") for r in pairs]
    if not args.live:
        print(f"EXPERIMENTAL DRY RUN | {args.queue} | {len(pairs)} proposed requests | 0 sent | no Jev metrics")
        print(bodies[0].decode("utf-8"))
        return
    api_key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not api_key:
        parser.error("TYPESAFE_API_KEY is required. No requests sent.")
    rows, models = [], set()
    with args.out.open("x", encoding="utf-8") as out:
        def log(obj):
            print(json.dumps(obj, ensure_ascii=False, allow_nan=False), file=out, flush=True)

        log({"type": "start", "split": args.split, "requested_model": args.model,
             "queue": args.queue, "audit_seed": args.seed if args.queue != "review" else None,
             "usd_per_million": prices, "pairs": len(pairs), "question": QUESTION})
        for pair, body in zip(pairs, bodies):
            start = time.monotonic()
            model, p, usage = send(body, api_key)
            models.add(model)
            addresses = [normalize(Record(**pair[k])).address for k in ("query", "candidate")]
            same_address = bool(addresses[0]) and addresses[0] == addresses[1]
            row = dict(type="pair", addresses_match=same_address, pair_id=pair["pair_id"], local=pair["score"],
                       request_sha256=hashlib.sha256(body).hexdigest(), model=model,
                       jev=p, truth=pair["truth"], usage=usage,
                       elapsed_s=round(time.monotonic() - start, 3))
            log(row)
            if len(models) != 1:
                raise ValueError("Model changed mid-run. No aggregate issued.")
            rows.append(row)
        summary = summarize(rows, args.queue, prices)
        log(summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
