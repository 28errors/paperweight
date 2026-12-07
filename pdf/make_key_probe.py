"""Does PDFium fire a keystroke handler (/AA /K) while typing?

If it does, the document needs no button and no Enter: typing alone runs the model, which is
the only genuinely clickable-free UX a browser PDF can offer. A click cannot fire JavaScript
in PDFium (verified separately), so this is the last lever worth testing.

The input field covers most of the page so a synthetic click cannot miss it. Every handler
appends to one log, so the first screenshot reveals which events fire and in what order.
"""
import pikepdf
from pikepdf import Dictionary, Name, String, Array

pdf = pikepdf.new()
page = pdf.add_blank_page(page_size=(500, 400))

font = pdf.make_indirect(Dictionary(
    Type=Name("/Font"), Subtype=Name("/Type1"), BaseFont=Name("/Helvetica")))
pdf.Root.AcroForm = pdf.make_indirect(Dictionary(
    Fields=Array([]),
    DA=String("/Helv 10 Tf 0 g"),
    DR=Dictionary(Font=Dictionary(Helv=font)),
    NeedAppearances=True,
))

page.obj.Contents = pdf.make_stream(
    b"BT /Helv 12 Tf 24 370 Td (keystroke probe) Tj ET "
    b"BT /Helv 9 Tf 24 348 Td (type in the big box) Tj ET "
    b"BT /Helv 8 Tf 24 96 Td (log below) Tj ET"
)

annots = Array([])


def add(name, rect, initial="", extra=None, fs=9):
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


# Big input field: 380pt wide, 120pt tall, high on the page so it is unmissable.
add("inp", [24, 150, 460, 330], initial="",
    extra={"AA": Dictionary(
        K=js(app("[key]")),
        V=js(app("[valid]")),
        F=js(app("[format]")),
    )}, fs=11)

add("log", [24, 110, 460, 140], initial="", fs=8)

page.obj.Annots = annots
pdf.save("pdf/probe_keys.pdf")
print("wrote pdf/probe_keys.pdf")
print("field inp covers x24-460, y150-330; log at x24-460, y110-140")
