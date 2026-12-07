"""Can a Format handler do real work in PDFium? It is one of only two events that fire.

The event log probe showed PDFium fires exactly two things: the catalog /OpenAction, and a
text field's /AA /F (Format). It does not fire button /A, button /AA /U, field /AA /K
(keystroke) or /AA /V (validate). That is why every button build failed in Chrome.

This probe checks that /AA /F is a usable trigger for a real job: the handler does arithmetic,
touches a second field, and records what it saw. If this works, the document can run from the
prompt field without any button at all.
"""
import pikepdf
from pikepdf import Dictionary, Name, String, Array

pdf = pikepdf.new()
page = pdf.add_blank_page(page_size=(470, 300))

font = pdf.make_indirect(Dictionary(
    Type=Name("/Font"), Subtype=Name("/Type1"), BaseFont=Name("/Helvetica")))
pdf.Root.AcroForm = pdf.make_indirect(Dictionary(
    Fields=Array([]),
    DA=String("/Helv 10 Tf 0 g"),
    DR=Dictionary(Font=Dictionary(Helv=font)),
    NeedAppearances=True,
))

page.obj.Contents = pdf.make_stream(
    b"BT /Helv 13 Tf 24 270 Td (Format handler can work) Tj ET "
    b"BT /Helv 9 Tf 24 246 Td (type in prompt, press Enter or click away) Tj ET "
    b"BT /Helv 9 Tf 24 205 Td (prompt) Tj ET "
    b"BT /Helv 9 Tf 24 145 Td (result) Tj ET"
)

annots = Array([])


def add(name, rect, initial="", extra=None, font_size=9):
    d = dict(
        Type=Name("/Annot"), Subtype=Name("/Widget"),
        FT=Name("/Tx"), F=4, T=String(name), TU=String(name),
        Rect=Array(rect), P=page.obj,
        DA=String("/Helv %d Tf 0 g" % font_size),
        V=String(initial),
    )
    if extra:
        d.update(extra)
    w = pdf.make_indirect(Dictionary(**d))
    annots.append(w)
    pdf.Root.AcroForm.Fields.append(w)
    return w


# The handler does work and reports what it saw. No buttons involved.
HANDLER = (
    'var p = this.getField("prompt");'
    'var r = this.getField("result");'
    'if (p && r) {'
    '  var s = p.value ? p.value : "";'
    '  var n = s.length;'
    '  var acc = 0;'
    '  for (var i = 0; i < n; i++) { acc += s.charCodeAt(i); }'
    '  r.value = "FORMAT RAN  chars=" + n + "  sum=" + acc + "  echo=" + s;'
    '}'
)

add("prompt", [24, 165, 440, 195], initial="",
    extra={"AA": Dictionary(F=Dictionary(
        S=Name("/JavaScript"),
        JS=pdf.make_stream(HANDLER.encode())))},
    font_size=10)

add("result", [24, 105, 440, 138], initial="PENDING", font_size=8)

page.obj.Annots = annots
pdf.save("pdf/probe_format.pdf")
print("wrote pdf/probe_format.pdf")
