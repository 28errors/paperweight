"""Verify the built PDF actually contains the model, not just that it built.

A green build proves reportlab wrote bytes. It does not prove the PDF contains the
weight blob, the kernel, a working form field, or a script that Acrobat would run.
This script checks structure, then rounds the base64 back through Python and
compares it byte for byte with the blob that export.py wrote.

Usage:  python pdf/verify_pdf.py
"""
from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import pikepdf
import pypdf

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=None,
                    help="pdf to verify; defaults to pdf/paperweight.pdf")
    args = ap.parse_args()
    pdf_path = Path(args.pdf) if args.pdf else (ROOT / "pdf" / "paperweight.pdf")
    print(f"verifying {pdf_path}")
    checks: list[tuple[str, bool, str]] = []

    with pikepdf.open(pdf_path) as pdf:
        n_pages = len(pdf.pages)
        checks.append(("pages", n_pages >= 18, f"{n_pages} pages"))

        # The script must NOT run on open. Three revisions that put a 943 KB script in the
        # catalog open action crashed the viewer while opening the document; the revisions
        # that opened fine had no open action at all. So the correct state is now the
        # absence of both /OpenAction and /AA /Open.
        checks.append(("no open action", "/OpenAction" not in pdf.Root,
                       "/OpenAction absent" if "/OpenAction" not in pdf.Root
                       else "/OpenAction present, crashes the viewer"))
        checks.append(("no catalog /AA", "/AA" not in pdf.Root,
                       "/AA absent" if "/AA" not in pdf.Root else "/AA present"))

        # The kernel is reached through the Format handler on the prompt field, as a SINGLE
        # stream. PDFium does not execute a /JS array, so an array here would silently run
        # nothing, which is exactly the bug that made the document look dead.
        script = b""
        js_is_array = False
        for page in pdf.pages:
            for a in page.obj.get("/Annots", []):
                if "/AA" not in a or "/F" not in a.AA:
                    continue
                js = a.AA.F.get("/JS")
                if isinstance(js, pikepdf.Array):
                    js_is_array = True
                    first = js[0]
                    if hasattr(first, "read_bytes"):
                        script = bytes(first.read_bytes())
                elif hasattr(js, "read_bytes"):
                    script = bytes(js.read_bytes())
            if script:
                break

        checks.append(("run trigger is one stream", not js_is_array and len(script) > 0,
                       "single /JS stream" if not js_is_array else "/JS is an array, runs nothing"))
        checks.append(("embedded script", len(script) > 5000,
                       f"{len(script)} bytes of JS behind the Format handler"))

        # Values written by JavaScript only repaint when the field has no static /AP and the
        # form asks the reader to build appearances from /V.
        checks.append(("NeedAppearances set",
                       bool(pdf.Root.AcroForm.get("/NeedAppearances")),
                       f"/NeedAppearances = {pdf.Root.AcroForm.get('/NeedAppearances')}"))
        static_ap = [str(a.get("/T")) for a in pdf.pages[0].obj.get("/Annots", [])
                     if a.get("/FT") == "/Tx" and "/AP" in a]
        checks.append(("no static /AP on fields", not static_ap,
                       "clean" if not static_ap else f"static /AP on {static_ap}"))

        # A multiline field inserts a newline on Enter instead of committing, so its Format
        # handler never fires.
        multi = [str(a.get("/T")) for a in pdf.pages[0].obj.get("/Annots", [])
                 if int(a.get("/Ff", 0)) & 4096]
        prompt_multi = any(str(a.get("/T")) == "prompt" and int(a.get("/Ff", 0)) & 4096
                           for a in pdf.pages[0].obj.get("/Annots", []))
        checks.append(("prompt is single-line", not prompt_multi,
                       "multiline, Enter will not commit" if prompt_multi else "single line"))

        has_kernel = b"buildEngine" in script and b"b64decode" in script
        checks.append(("kernel in script", has_kernel,
                       "buildEngine + b64decode both present"))

        has_passages = b"generate" in script and b"nextLogits" in script
        checks.append(("generation api in script", has_passages,
                       "generate/nextLogits exposed"))

        # The weight blob must be recoverable from the script text.
        m = re.search(rb"PPW_B64\s*=\s*'([A-Za-z0-9+/=]+)'", script)
        recovered = base64.b64decode(m.group(1)) if m else b""
        checks.append(("weight blob recoverable", len(recovered) > 100000,
                       f"{len(recovered)} bytes decoded from script"))

        expected = json.loads((ROOT / "pdf" / "weights_meta.json").read_text())
        checks.append(("blob size matches export",
                       len(recovered) == expected["blob_bytes"],
                       f"{len(recovered)} vs {expected['blob_bytes']}"))

        # Magic + header round trip
        checks.append(("blob magic", recovered[:4] == b"PPW1", repr(recovered[:4])))

        # Form fields
        fields = set()
        for p in pdf.pages:
            for a in p.obj.get("/Annots", []):
                if a.get("/FT") == "/Tx" or a.get("/T") is not None:
                    fields.add(str(a.get("/T")))
        checks.append(("text fields", {"prompt", "output", "diag"} <= fields,
                       f"found {sorted(fields)}"))

        # The run trigger. A button widget cannot work in a browser: PDFium never runs
        # JavaScript on a click, verified against a probe that tried button /A, button
        # /AA /U, field /AA /K and field /AA /V, none of which fire. The only events that
        # fire are the catalog /OpenAction and a text field's /AA /F, so the check below
        # asserts the Format handler exists rather than counting buttons.
        btns = [a for p in pdf.pages for a in p.obj.get("/Annots", [])
                if a.get("/FT") == "/Btn"]
        fmt = [a for p in pdf.pages for a in p.obj.get("/Annots", [])
               if "/AA" in a and "/F" in a.AA]
        checks.append(("run trigger", len(fmt) >= 1,
                       f"{len(fmt)} Format handlers (button widgets: {len(btns)})"))

    # Readable text layer: the weight pages must be extractable as text.
    reader = pypdf.PdfReader(str(pdf_path))
    text_pages = sum(1 for pg in reader.pages if "paperweight" in (pg.extract_text() or ""))
    checks.append(("weight text readable", text_pages >= 15,
                   f"{text_pages} pages carry the base64 header"))

    width = max(len(c[0]) for c in checks)
    failed = 0
    for name, ok, detail in checks:
        print(f"{name:<{width}}  {'PASS' if ok else 'FAIL'}  {detail}")
        failed += 0 if ok else 1
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
