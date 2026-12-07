"""Do mouse events fire on a TEXT field?

A button widget cannot run JavaScript in PDFium, but a text field can be clicked for real.
If /AA /U (mouse up), /AA /D (mouse down), /AA /E (mouse enter) or /AA /X (mouse exit) fire on
a text field, then a click-to-run control is possible: draw the coloured "Ask" label, put a
transparent text field over it, and run the model from the mouse handler.

Four fields, each with one handler, all writing to a shared log. One click tells us which
event names are honoured.
"""
import pikepdf
from pikepdf import Dictionary, Name, String, Array

pdf = pikepdf.new()
page = pdf.add_blank_page(page_size=(500, 420))

font = pdf.make_indirect(Dictionary(
    Type=Name("/Font"), Subtype=Name("/Type1"), BaseFont=Name("/Helvetica")))
pdf.Root.AcroForm = pdf.make_indirect(Dictionary(
    Fields=Array([]),
    DA=String("/Helv 10 Tf 0 g"),
    DR=Dictionary(Font=Dictionary(Helv=font)),
    NeedAppearances=True,
))

page.obj.Contents = pdf.make_stream(
    b"BT /Helv 12 Tf 24 390 Td (mouse event probe) Tj ET "
    b"BT /Helv 9 Tf 24 368 Td (click each coloured box once, then read the log) Tj ET "
    b"BT /Helv 8 Tf 24 100 Td (log) Tj ET"
)

annots = Array([])


def add(name, rect, extra=None, fs=9, initial=""):
    d = dict(
        Type=Name("/Annot"), Subtype=Name("/Widget"),
        FT=Name("/Tx"), F=4, T=String(name), TU=String(name),
        Rect=Array(rect), P=page.obj,
        DA=String("/Helv %d Tf 0 g" % fs),
        V=String(initial),
    )
    if extra:
        d.update(extra)
    w = pdf.make_indirect(Dictionary(**d))
    annots.append(w)
    pdf.Root.AcroForm.Fields.append(w)
    return w


def app(tag):
    return ('var f=this.getField("log");'
            'if(f){f.value=(f.value?f.value+" ":"")+"%s";}' % tag)


def js(expr):
    return Dictionary(S=Name("/JavaScript"), JS=pdf.make_stream(expr.encode()))


# Four coloured strips, each a text field with one mouse handler.
strips = [
    ("fU", "/U", "[U]", (24, 300, 460, 340), (0.11, 0.31, 0.85)),
    ("fD", "/D", "[D]", (24, 250, 460, 290), (0.42, 0.45, 0.52)),
    ("fE", "/E", "[E]", (24, 200, 460, 240), (0.15, 0.45, 0.20)),
    ("fX", "/X", "[X]", (24, 150, 460, 190), (0.55, 0.25, 0.20)),
]

for name, key, tag, rect, col in strips:
    d = {}
    d[key.lstrip("/")] = js(app(tag))
    add(name, rect, extra={"AA": Dictionary(**d)}, fs=9)
    # draw the fill underneath so the field is visibly a target
    page.obj.Contents = pdf.make_stream(
        page.obj.Contents.read_bytes()
        + (f"q {col[0]} {col[1]} {col[2]} rg {rect[0]} {rect[1]} "
           f"{rect[2]-rect[0]} {rect[3]-rect[1]} re f Q").encode()
    )

add("log", [24, 112, 460, 142], fs=8)

page.obj.Annots = annots
pdf.save("pdf/probe_mouse.pdf")
print("wrote pdf/probe_mouse.pdf")
print("strips: U(blue) D(grey) E(green) X(red), each with one AA handler")
