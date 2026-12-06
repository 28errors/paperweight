#!/usr/bin/env python3
"""Audit the PDF as a downloadable file, not as a build artifact.

The target is: someone double-clicks the PDF and it works, offline, with no install. What
that actually requires is narrower than "the build succeeded", and each requirement is a
different failure mode:

  1. the script must run on OPEN, not on a button press the reader has to discover
  2. the script must not need any network, including no font or resource fetches
  3. the script must not touch the file system or launch anything
  4. the weights must be inside the file, not referenced
  5. the form fields the script writes to must exist
  6. the file must open in a reader that does not sandbox Acrobat JavaScript

This checks 1 to 5 by reading the PDF objects. 6 cannot be checked here: it is a property of
the reader, and it is the one thing that genuinely blocks the file on some setups.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import pikepdf

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "pdf" / "paperweight.pdf"


def _pdf_path() -> Path:
    """--pdf overrides, because the repo now builds more than one edition."""
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--pdf", default=None)
    known, _ = ap.parse_known_args()
    return Path(known.pdf) if known.pdf else PDF


def walk(obj, depth=0, seen=None):
    """Yield (key_path, value) for every indirect object, so JS can be found wherever it is."""
    if seen is None:
        seen = set()
    if depth > 6 or id(obj) in seen:
        return
    seen.add(id(obj))
    yield obj
    try:
        items = obj.items()
    except (AttributeError, TypeError):
        return
    for key, value in items:
        if isinstance(value, pikepdf.Object):
            yield from walk(value, depth + 1, seen)


def main() -> None:
    pdf = pikepdf.open(_pdf_path())
    size = _pdf_path().stat().st_size
    checks = []

    print(f"file    {PDF.name}  {size:,} bytes  {len(pdf.pages)} pages\n")

    # ---- 1. auto-run on open, with a correctly typed action ----
    auto = None
    try:
        auto = pdf.Root.get("/AA")
    except Exception:
        pass
    open_action = auto.get("/Open") if auto is not None else None
    has_open = open_action is not None
    subtype = str(open_action.get("/S")) if has_open and "/S" in open_action else None
    typed_js = False
    if has_open:
        try:
            js = open_action.get("/JS")
            typed_js = js is not None and len(js.read_bytes()) > 10_000
        except Exception:
            typed_js = False
    checks.append(("runs on open (/AA /Open exists)", has_open,
                   "present" if has_open else "MISSING"))
    checks.append(("open action is /S /JavaScript", subtype == "/JavaScript",
                   f"/S = {subtype}"))
    checks.append(("script reachable as /JS", typed_js,
                   "yes" if typed_js else "no - bare stream at /Open runs nothing"))

    # ---- 2/3. what does the script actually do? ----
    scripts: list[bytes] = []

    # Read the open action's script directly, since that is where the whole program lives.
    if has_open:
        try:
            js = open_action.get("/JS")
            if js is not None:
                scripts.append(js.read_bytes())
        except Exception:
            pass

    def collect(node, seen=None):
        """Find every /JavaScript action anywhere in the object graph."""
        if seen is None:
            seen = set()
        if not isinstance(node, pikepdf.Object) or id(node) in seen:
            return
        seen.add(id(node))
        try:
            if node.get("/S") == "/JavaScript":
                js = node.get("/JS")
                if js is not None:
                    try:
                        raw = js.read_bytes()
                    except Exception:
                        raw = str(js).encode("utf-8", "replace")
                    scripts.append(raw)
        except Exception:
            pass
        try:
            for value in node.values():
                if isinstance(value, pikepdf.Object):
                    collect(value, seen)
        except (AttributeError, TypeError):
            pass

    collect(pdf.Root)
    total_js = sum(len(s) for s in scripts)
    blob = b"".join(scripts)

    def find(pattern: str) -> int:
        return blob.lower().count(pattern.encode())

    net = sum(find(p) for p in ("XMLHttpRequest", "fetch(", "http://", "https://"))
    fs = sum(find(p) for p in ("app.launchURL", "app.openDoc", "this.importDataObject",
                               "util.readFileIntoStream", "app.doc.createDataObject"))
    checks.append(("no network calls in script", net == 0, f"{net} hits"))
    checks.append(("no file system or launch calls", fs == 0, f"{fs} hits"))
    checks.append(("script embedded, not linked", total_js > 10_000, f"{total_js:,} bytes"))

    # ---- 4. weights inside the file ----
    # Read the script stream and look for the blob there. Scraping page text was wrong: the
    # base64 is printed as page CONTENT for a human to read, but the authoritative copy the
    # engine decodes is the one in /JS, and that is what has to exist.
    b64_blobs = 0
    for s in scripts:
        b64_blobs += s.count(b"var PPW_B64")
        b64_blobs += s.count(b"UFBXMV")   # base64 of the PPW1 magic
    page_headers = 0
    if not scripts:
        for page in pdf.pages[:200]:
            try:
                t = page.extract_text() or ""
            except Exception:
                continue
            page_headers += t.count("PPW1")
    checks.append(("weight data inside the file",
                   b64_blobs > 0 or page_headers > 0,
                   f"{b64_blobs} blob markers in script, {page_headers} on printed pages"))

    # ---- 5. form fields the script writes ----
    fields = set()

    def collect_fields(node):
        if isinstance(node, pikepdf.Object):
            try:
                t = node.get("/T")
                if t is not None:
                    fields.add(str(t))
                for value in node.values():
                    collect_fields(value)
            except (AttributeError, TypeError):
                pass

    for page in pdf.pages:
        annots = page.get("/Annots")
        if annots:
            for a in annots:
                collect_fields(a)

    need = {"prompt", "output", "diag"}
    have = need <= fields
    checks.append(("form fields the script writes", have,
                   f"found {sorted(fields)}"))

    # ---- report ----
    print(f"{'check':<38} {'result':<6} detail")
    print("-" * 90)
    for name, ok, detail in checks:
        print(f"{name:<38} {'PASS' if ok else 'FAIL':<6} {detail}")

    ok_all = all(c[1] for c in checks)
    print(f"\n{sum(1 for c in checks if c[1])}/{len(checks)} offline checks pass")

    # ---- what the script says, so behaviour is inspectable ----
    print("\nscript behaviour, from the embedded source:")
    lowered = blob.decode("latin-1", errors="replace")
    for probe, why in (
        ("ppwInit", "initialises the engine on open"),
        ("PPWDOC.getField", "reads fields through the document object"),
        ("PPW.buildEngine", "decodes and builds the model"),
        ("PPW_RET.build", "builds the BM25 index"),
        ("PPW_ASK.build", "builds the grounded asker"),
    ):
        n = lowered.count(probe)
        print(f"  {probe:<20} {'yes' if n else 'NO ':>3}  x{n}   ({why})")

    (ROOT / "eval" / "pdf_offline_audit.json").write_text(json.dumps({
        "file_bytes": size,
        "pages": len(pdf.pages),
        "js_bytes": total_js,
        "checks": [{"name": n, "pass": ok, "detail": d} for n, ok, d in checks],
        "all_pass": ok_all,
    }, indent=1), encoding="utf-8")
    print("\nwrote eval/pdf_offline_audit.json")


if __name__ == "__main__":
    main()
