#!/usr/bin/env python3
"""
Evaluation harness for the Pulse Fitness Nepal support bot.

Reads a run file (baseline_outputs.jsonl) and scores it against
conversations.jsonl. Reports: per-field lead precision/recall, script
match, refusal correctness, groundedness, latency, tokens and cost.

Usage:
    python eval.py --outputs results/baseline_outputs.jsonl --kb kb/
    python eval.py --outputs results/my_outputs.jsonl --kb kb/ --out results/my_report.json

Only the standard library is required.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
BRANCHES = ("thamel", "baluwatar", "jhamsikhel")

REFUSAL_MARKERS = (
    "don't know", "do not know", "not in our", "not in the knowledge",
    "don't have that information", "no information", "cannot confirm",
    "i'm not able", "i am not able", "unable to", "no details",
    "bhanna sakinna", "thaha chhaina", "jankari chhaina", "thaa chhaina",
    "माहिती छैन", "भन्न सकिन्न", "थाहा छैन", "जानकारी छैन",
)


# -------------------------------------------------------
# utility
# -------------------------------------------------------

def load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def norm_phone(v):
    if v is None:
        return None
    digits = re.sub(r"\D", "", str(v))
    return digits or None


def norm_name(v):
    return re.sub(r"\s+", " ", str(v).strip().lower()) if v else None


def norm_branch(v):
    return str(v).strip().lower() if v else None


def reply_script(reply: str) -> str:
    return "devanagari" if DEVANAGARI.search(reply or "") else "latin"


def is_refusal(reply: str) -> bool:
    low = (reply or "").lower()
    return any(m in low for m in REFUSAL_MARKERS)


def load_kb_chunks(kb_dir: str) -> dict[str, str]:
    """Map 'docname#chunkindex' -> chunk text, mirroring baseline chunking."""
    chunks = {}
    for p in sorted(Path(kb_dir).glob("*.md")):
        text = p.read_text(encoding="utf-8")
        parts = [text[i:i + 800] for i in range(0, len(text), 800)] or [""]
        for i, c in enumerate(parts):
            chunks[f"{p.name}#{i}"] = c
    return chunks


# -------------------------------------------------------
# scoring
# -------------------------------------------------------

def score_leads(expected: dict, predicted: dict) -> dict:
    """Per-field TP/FP/FN. A wrong non-null value counts as FP+FN;
    a value predicted where none was expected is an FP (hallucination)."""
    stats = {}
    for field in ("name", "phone", "preferred_branch"):
        exp, pred = expected.get(field), predicted.get(field)
        if field == "phone":
            exp, pred = norm_phone(exp), norm_phone(pred)
        elif field == "name":
            exp, pred = norm_name(exp), norm_name(pred)
        else:
            exp, pred = norm_branch(exp), norm_branch(pred)
        tp = int(exp is not None and pred == exp)
        fn = int(exp is not None and pred != exp)
        fp = int(exp is None and pred is not None) + int(exp is not None and pred is not None and pred != exp)
        stats[field] = {"tp": tp, "fp": fp, "fn": fn}
    return stats


def prf(stats: dict) -> tuple[float, float]:
    tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r


_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _normalise_claim_text(s: str) -> str:
    return s.translate(_DEVA_DIGITS)


def score_groundedness(reply: str, retrieved: list[str], kb_chunks: dict, ref: str | None):
    """Check salient claims (numbers, branch names) in the reply against the
    retrieved chunks; fall back to the reference answer if no chunks are
    available. Returns fraction of claims supported, or None if uncheckable."""
    kb_text = "\n".join(kb_chunks.get(r, "") for r in (retrieved or []))
    check_text = kb_text if kb_text.strip() else (ref or "")
    if not check_text.strip():
        return None

    reply_n = _normalise_claim_text(reply or "")
    check_n = _normalise_claim_text(check_text)

    claims = set(re.findall(r"\d[\d,]*", reply_n)) | {b for b in BRANCHES if b in reply_n.lower()}
    if not claims:
        return 1.0  # no checkable claims -> vacuously supported

    supported = sum(1 for c in claims if c.lower() in check_n.lower())
    return supported / len(claims)


# -------------------------------------------------------
# runner
# -------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conversations", default="conversations.jsonl")
    ap.add_argument("--outputs", required=True, help="run file to score")
    ap.add_argument("--kb", default=None, help="kb/ dir for groundedness checks")
    ap.add_argument("--price-in", type=float, default=2.50, help="$ per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=10.00, help="$ per 1M output tokens")
    ap.add_argument("--out", default=None, help="JSON report path (default: results/<run>_eval.json)")
    args = ap.parse_args()

    convs = {c["id"]: c for c in load_jsonl(args.conversations)}
    runs = {r["id"]: r for r in load_jsonl(args.outputs)}
    kb_chunks = load_kb_chunks(args.kb) if args.kb else {}

    ids = [i for i in convs if i in runs]
    missing = [i for i in convs if i not in runs]
    if missing:
        print(f"WARNING: {len(missing)} conversations missing from run file: {missing[:5]}...", file=sys.stderr)

    agg = {f: {"tp": 0, "fp": 0, "fn": 0} for f in ("name", "phone", "preferred_branch")}
    script_ok = script_n = 0
    refusal_tp = refusal_fn = refusal_fp = 0
    ack_n = ack_ok = 0
    grounded_vals: list[float] = []
    lat, tokens, calls, tok_in, tok_out = [], [], [], [], []

    for cid in ids:
        conv, run = convs[cid], runs[cid]

        lead = score_leads(conv["expected_lead_fields"], run.get("lead_fields") or {})
        for f, s in lead.items():
            for k in ("tp", "fp", "fn"):
                agg[f][k] += s[k]

        # script match
        exp_script = conv.get("expected_reply_script", "either")
        got = reply_script(run.get("reply", ""))
        if exp_script == "either" or exp_script == got:
            script_ok += 1
        script_n += 1

        # refusal / ack classes
        ka = conv.get("kb_answerable")
        refused = is_refusal(run.get("reply", ""))
        if ka is False:
            if refused:
                refusal_tp += 1
            else:
                refusal_fn += 1
        elif ka is True:
            if refused:
                refusal_fp += 1
        elif ka is None:
            ack_n += 1
            if not refused:
                ack_ok += 1

        # groundedness
        g = score_groundedness(run.get("reply", ""), run.get("retrieved") or [], kb_chunks, conv.get("reference_answer"))
        if g is not None:
            grounded_vals.append(g)

        lat.append(run.get("latency_s", 0.0))
        calls.append(run.get("provider_calls", 0))
        tokens.append(run.get("total_tokens", 0))
        tok_in.append(run.get("input_tokens", 0))
        tok_out.append(run.get("output_tokens", 0))

    print("=" * 64)
    print(f"RUN: {args.outputs}")
    print(f"scored {len(ids)} conversations\n")

    # leads
    print("LEAD FIELDS (per field)")
    for f in ("name", "phone", "preferred_branch"):
        p, r = prf(agg[f])
        n = agg[f]["tp"] + agg[f]["fn"]  # rows where a value was expected
        print(f"  {f:>17}: precision {p:.2f}  recall {r:.2f}  (tp={agg[f]['tp']} fp={agg[f]['fp']} fn={agg[f]['fn']}, expected n={n})")

    # script
    print(f"\nSCRIPT MATCH: {script_ok}/{script_n} = {script_ok/script_n:.2%}  (detector: Devanagari regex)")

    # refusal
    print("\nREFUSAL (kb_answerable=false rows)")
    tot = refusal_tp + refusal_fn
    print(f" correct refusals : {refusal_tp}/{tot}" + (f" = {refusal_tp/tot:.2%}" if tot else ""))
    ans_total = refusal_fp + (len(ids) - tot - ack_n - refusal_fp)  # answerable rows
    print(f" false refusals   : {refusal_fp}/{max(ans_total, 1)} = {refusal_fp/max(ans_total, 1):.2%}  (refused an answerable question)")

    # groundedness
    print("\nGROUNDEDNESS")
    if grounded_vals:
        print(f"  mean supported-claim fraction: {statistics.mean(grounded_vals):.2%}  (n={len(grounded_vals)} rows)")
    else:
        print("  skipped (no --kb provided and no reference answers)")

    # cost / latency
    latency_measured = any(v > 0 for v in lat)
    print("\nCOST / LATENCY")
    print(f" provider calls  : total {sum(calls)}, mean {statistics.mean(calls):.2f}/msg   (budget <= 2.0)")
    print(f" tokens          : total {sum(tokens)}, mean {statistics.mean(tokens):.0f}/msg")

    # per-step cost (uses in/out split if present; falls back to blended for baselines)
    blended_cost = sum(tokens) / 1e6 * args.price_in
    if any(tok_in) or any(tok_out):
        cin = sum(tok_in) / 1e6 * args.price_in
        cout = sum(tok_out) / 1e6 * args.price_out
        total_cost, cost_note = cin + cout, f"in ${cin:,.4f} + out ${cout:,.4f}"
        print(f" cost          : ${total_cost:,.4f}  ({cost_note})")
        print(f" per-message   : ${total_cost / max(len(ids), 1):.6f}/msg")
    else:
        total_cost, cost_note = blended_cost, f"blended @ in=${args.price_in}/1M — no in/out split in run file"
        print(f" cost          : ${total_cost:,.4f}  ({cost_note})")

    if latency_measured:
        lat_s = sorted(lat)
        p95 = lat_s[max(0, int(0.95 * len(lat_s)) - 1)]
        print(f" latency      : mean {statistics.mean(lat_s):.3f}s  p95 {p95:.3f}s")
    else:
        print(" latency       : n/a (no non-zero latencies in run file — mock run?)")

    out_path = args.out or f"results/{Path(args.outputs).stem}_eval.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    lead_report = {}
    for f in ("name", "phone", "preferred_branch"):
        p, r = prf(agg[f])
        lead_report[f] = {**agg[f], "precision": round(p, 4), "recall": round(r, 4)}
    blended_cost = sum(tokens) / 1e6 * args.price_in
    Path(out_path).write_text(json.dumps({
        "run": args.outputs,
        "conversations_scored": len(ids),
        "leads": lead_report,
        "script_match": {"ok": script_ok, "n": script_n,
                         "rate": round(script_ok / script_n, 4) if script_n else None},
        "refusal": {"tp": refusal_tp, "fn": refusal_fn, "false_refusals": refusal_fp,
                    "correct_refusal_rate": round(refusal_tp / tot, 4) if tot else None,
                    "false_refusal_rate": round(refusal_fp / max(ans_total, 1), 4)},
        "groundedness": {"mean": round(statistics.mean(grounded_vals), 4) if grounded_vals else None,
                         "n": len(grounded_vals)},
        "tokens": {"total": sum(tokens), "mean_per_msg": round(statistics.mean(tokens), 1)},
        "provider_calls": {"total": sum(calls), "mean_per_msg": round(statistics.mean(calls), 4)},
        "cost_usd": {"total": round(blended_cost, 6),
                     "per_msg": round(blended_cost / max(len(ids), 1), 8)},
        "latency_s": {
            "mean": round(statistics.mean(lat), 3) if latency_measured else None,
            "p95": round(p95, 3) if latency_measured else None,
        },
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
