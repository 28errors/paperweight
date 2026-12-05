"""Does the README cover the terms a recruiter or an ATS would look for?

Not a vanity metric: the posting names specific technologies, and a README that never
mentions "PyTorch" or "retrieval" is invisible to both keyword search and a human
skimming for fit. Prints the terms found, and flags the JD terms that are absent so
the gaps stay visible rather than getting quietly ticked.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Terms the Microsoft AI/ML & LLM intern posting mentions, plus the plain-language
# equivalents a reader would search for.
JD_TERMS = {
    "Python": ["python"],
    "PyTorch": ["pytorch", "torch"],
    "ML frameworks": ["pytorch", "tensorflow", "framework"],
    "model evaluation": ["evaluation", "evaluate", "held-out", "baseline", "perplexity"],
    "retrieval systems": ["retrieval", "bm25", "ranking", "search"],
    "RAG": ["rag", "retrieval-augmented", "grounded", "citation"],
    "LLM": ["language model", "transformer", "llm"],
    "prompt engineering": ["prompt", "condition"],
    "APIs": ["api", "fastapi", "endpoint"],
    "cloud": ["cloud", "deploy", "kubernetes", "docker"],
    "distributed": ["distributed", "queue", "worker", "concurrency"],
    "performance": ["performance", "latency", "throughput", "optimisation", "optimization"],
    "observability": ["observability", "prometheus", "metrics", "instrumented"],
    "data structures / algorithms": ["algorithm", "manifest", "quantisation", "quantization"],
    "testing": ["test", "parity", "verify", "check"],
}


def main() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    low = readme.lower()

    present, missing = {}, []
    for label, keys in JD_TERMS.items():
        hits = {k: len(re.findall(re.escape(k), low)) for k in keys}
        total = sum(hits.values())
        if total:
            present[label] = (total, sorted((k for k, v in hits.items() if v), key=str))
        else:
            missing.append(label)

    width = max(len(k) for k in JD_TERMS)
    print(f"{'JD term':<{width}}  {'hits':>5}  matched")
    print("-" * (width + 60))
    for label in JD_TERMS:
        if label in present:
            n, keys = present[label]
            print(f"{label:<{width}}  {n:>5}  {', '.join(keys)}")
        else:
            print(f"{label:<{width}}  {'0':>5}  ** MISSING **")

    print(f"\n{len(present)}/{len(JD_TERMS)} JD areas have language in the README")
    if missing:
        print("gaps (honest, not hidden): " + ", ".join(missing))

    # AI-slop scan: the tells that make a README read as generated.
    tells = {
        "em dash": readme.count("\u2014"),
        "curly quote": readme.count("\u2019") + readme.count("\u201c"),
        "emoji": len(re.findall(r"[\U0001F300-\U0001FAFF\u2700-\u27BF]", readme)),
        "bold-label bullets": len(re.findall(r"^\s*-\s+\*\*[^*]+\*\*:", readme, re.M)),
        "'delve'/'crucial'/'seamless'": len(re.findall(
            r"\b(delve|crucial|seamless|leverage|robust|cutting-edge|game-chang)", low)),
        "exclamation marks": readme.count("!"),
    }
    print("\nprose tells:")
    for k, v in tells.items():
        print(f"  {k:<32} {v}")

    words = len(readme.split())
    print(f"\nREADME length: {len(readme)} chars, {words} words, "
          f"{readme.count(chr(10))} lines")
    (ROOT / "docs" / "readme_check.json").write_text(
        json.dumps({"present": present, "missing": missing, "tells": tells,
                    "words": words}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
