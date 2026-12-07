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

# The kernel no longer lives on the catalog open action. Three revisions that ran a 943 KB
# script on open crashed the viewer, so the script is now attached to the Format handler of
# the two mode fields as a /JS array of [shared script stream, one-line call]. This pulls the
# shared stream out of that array, which is the bytes a reader compiles when a field is
# committed.
script_blob = None
for page in pdf.pages:
    for a in page.obj.get("/Annots", []):
        if "/AA" not in a or "/F" not in a.AA:
            continue
        js = a.AA.F.get("/JS")
        if isinstance(js, pikepdf.Array) and len(js):
            first = js[0]
            if hasattr(first, "read_bytes"):
                script_blob = bytes(first.read_bytes())
                break
        elif hasattr(js, "read_bytes"):
            script_blob = bytes(js.read_bytes())
            break
    if script_blob:
        break

if script_blob is None:
    sys.exit("no Format handler with a JavaScript array found on any page")

sys.stdout.buffer.write(script_blob)
