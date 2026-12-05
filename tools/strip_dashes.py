import io, re, pathlib

files = ["web/index.html", "pdf/build_pdf.py", "README.md"]
for f in files:
    p = pathlib.Path(f)
    if not p.exists():
        continue
    s = p.read_text(encoding="utf-8")
    before = s.count("\u2014") + s.count("\u2013")
    s = s.replace(" \u2014 ", ", ")
    s = s.replace("\u2014", ", ")
    s = s.replace("\u2013", "-")
    p.write_text(s, encoding="utf-8", newline="\n")
    print(f, "replaced", before)
