"""Dump the document-level JavaScript out of a PDF to stdout.

Exists so the Node harness can execute the exact bytes that Acrobat would, without
needing pikepdf on the JavaScript side.

Two shapes are handled on purpose, because getting this wrong is how a structural bug hid
for several builds:

  * correct:  /AA << /Open << /S /JavaScript /JS (stream) >> >>
  * broken:   /AA << /Open (stream) >>            <- no /S, so a reader runs nothing

The broken shape is accepted with a warning rather than silently returned, so a harness run
against a bad file says so instead of appearing to pass.
"""
import sys
from pathlib import Path

import pikepdf

path = Path(sys.argv[1])
pdf = pikepdf.open(path)

aa = pdf.Root.get("/AA")
if aa is None:
    sys.exit("no /AA on catalog")

open_action = aa.get("/Open")
if open_action is None:
    sys.exit("no /AA/Open")

# Preferred shape: an action dictionary carrying /S and /JS.
try:
    subtype = open_action.get("/S")
except Exception:
    subtype = None

if subtype is not None:
    if str(subtype) != "/JavaScript":
        sys.exit(f"/AA/Open is an action of type {subtype}, not JavaScript")
    js = open_action.get("/JS")
    if js is None:
        sys.exit("/AA/Open has /S /JavaScript but no /JS")
    try:
        sys.stdout.buffer.write(bytes(js.read_bytes()))
    except Exception as exc:
        sys.exit(f"/JS is not a readable stream: {exc}")
    sys.exit(0)

# Legacy shape: a bare stream. Readable here but NOT valid for a reader.
sys.stderr.write(
    "WARNING: /AA/Open is a bare stream with no /S. This extracts fine but Acrobat will "
    "not execute it. Rebuild with pdf/build_pdf.py.\n"
)
try:
    sys.stdout.buffer.write(bytes(open_action.read_bytes()))
except Exception as exc:
    sys.exit(f"/AA/Open is neither an action nor a stream: {exc}")
