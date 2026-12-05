"""Dump the document-level JavaScript out of a PDF to stdout.

Exists so the Node harness can execute the exact bytes that Acrobat would, without
needing pikepdf on the JavaScript side.
"""
import sys
from pathlib import Path

import pikepdf

pdf = pikepdf.open(Path(sys.argv[1]))
aa = pdf.Root.get("/AA")
if aa is None:
    sys.exit("no /AA on catalog")
stream = aa.get("/Open")
if stream is None:
    sys.exit("no /AA/Open")
sys.stdout.buffer.write(bytes(stream.read_bytes()))
