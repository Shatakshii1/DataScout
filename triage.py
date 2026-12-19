"""Classify why dev-eval questions failed. Usage: python triage.py eval/runs/<file>.jsonl"""
import json, re, sys, unicodedata

for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    if r["passed"]:
        continue
    failed = [k for k, v in r["components"].items() if not v]
    print(f"\n=== {r['id']} [{r['category']}] failed: {failed}")
    a = r["answer"]
    if "citations" in failed:
        print("  citations the grader parsed :", r["citations"]["n_text_cites"], "text,", r["citations"]["n_accession_cites"], "accession")
        print("  grader says invalid          :", r["citations"]["invalid"])
        for seg in re.findall(r"\[[^\]]{3,90}\]|\([^)]*accession[^)]*\)", a, flags=re.I):
            odd = sorted({f"U+{ord(c):04X} {unicodedata.name(c, '?')}" for c in seg if ord(c) > 127})
            print("  candidate citation           :", repr(seg), ("<-- NON-ASCII: " + "; ".join(odd)) if odd else "")
        if not re.search(r"\[[^\]]+\]|accession", a, re.I):
            print("  (answer contains no bracketed or accession-style citation at all)")
        seen = [(t["name"], t["input"].get("tickers") or t["input"].get("ticker")) for t in r["trace"]]
        print("  tools called                 :", seen)
    if "numbers" in failed or "grounded" in failed:
        print("  missing gold numbers         :", r["numbers"]["missing"])
        for raw in r["numbers"]["ungrounded"]:
            i = a.find(raw)
            print(f"  ungrounded {raw!r:>16} in context: ...{a[max(0, i-40):i+len(raw)+25]!r}...")
    if "abstain" in failed:
        print("  tool outputs (so: did the data actually exist?):")
        for t in r["trace"]:
            print("   -", t["name"], t["input"], "->", t["output"][:150].replace("\n", " "))
        print("  answer:", a[:300].replace("\n", " "))
