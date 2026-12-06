"""Decisive PDF JavaScript probe for PDFium (Chrome).

Why the earlier probe was inconclusive: I gave each text field a static /AP appearance
stream. A viewer that sets /V from JavaScript still paints the /AP unless it regenerates
it, so an empty box proves nothing about whether the script ran. And app.alert() is not
implemented in PDFium at all, so a missing dialog proves nothing either.

This probe therefore gives the fields NO /AP and sets /NeedAppearances true. PDFium
generates the appearance from /V, so if a value appears in a box, the script genuinely ran.

  field `open_js`  - written by the catalog /OpenAction
  field `btn_js`   - written by clicking the orange button
"""
import pikepdf
from pikepdf import Dictionary, Name, String, Array

pdf = pikepdf.new()
page = pdf.add_blank_page(page_size=(460, 320))

font = pdf.make_indirect(Dictionary(
    Type=Name("/Font"), Subtype=Name("/Type1"), BaseFont=Name("/Helvetica")))
pdf.Root.AcroForm = pdf.make_indirect(Dictionary(
    Fields=Array([]),
    DA=String("/Helv 11 Tf 0 g"),
    DR=Dictionary(Font=Dictionary(Helv=font)),
    NeedAppearances=True,
))

page.obj.Contents = pdf.make_stream(
    b"BT /Helv 12 Tf 30 290 Td (PDFium JavaScript probe) Tj ET "
    b"BT /Helv 9 Tf 30 262 Td (field open_js, written by the catalog OpenAction) Tj ET "
    b"BT /Helv 9 Tf 30 192 Td (field btn_js, written by the button) Tj ET"
)

annots = Array([])


def text_field(name, rect, initial=""):
    """No /AP on purpose: let the viewer generate it from /V."""
    w = pdf.make_indirect(Dictionary(
        Type=Name("/Annot"), Subtype=Name("/Widget"),
        FT=Name("/Tx"), F=4, T=String(name), TU=String(name),
        Rect=Array(rect), P=page.obj,
        DA=String("/Helv 11 Tf 0 g"),
        V=String(initial),
    ))
    annots.append(w)
    pdf.Root.AcroForm.Fields.append(w)
    return w


text_field("open_js", [30, 220, 430, 248], "PENDING")
text_field("btn_js", [30, 150, 430, 178], "PENDING")

ap = (b"q 0.85 0.62 0.30 rg 0 0 150 30 re f Q "
      b"q 0.1 0.1 0.1 rg BT /Helv 11 Tf 34 10 Td (PRESS ME) Tj ET Q")
# An /AP /N stream must be a Form XObject: without /BBox a viewer cannot place it and
# falls back to /MK, which is why the button did not paint in the first probe.
ap_stream = pdf.make_stream(ap)
ap_stream.Type = Name("/XObject")
ap_stream.Subtype = Name("/Form")
ap_stream.BBox = Array([0, 0, 150, 30])
btn = pdf.make_indirect(Dictionary(
    Type=Name("/Annot"), Subtype=Name("/Widget"),
    FT=Name("/Btn"), Ff=1 << 16, F=4,
    T=String("btn"), TU=String("PRESS ME"),
    Rect=Array([30, 100, 180, 130]), P=page.obj,
    DA=String("/Helv 11 Tf 0.1 0.1 0.1 rg"),
    MK=Dictionary(CA=String("PRESS ME")),
    AP=Dictionary(N=ap_stream),
    A=Dictionary(S=Name("/JavaScript"),
                 JS=pdf.make_stream(
                     b'this.getField("btn_js").value = "BUTTON_RAN";')),
))
annots.append(btn)
pdf.Root.AcroForm.Fields.append(btn)

page.obj.Annots = annots

# Catalog OpenAction is the form that DoomPDF and llm.pdf rely on.
pdf.Root.OpenAction = pdf.make_indirect(Dictionary(
    S=Name("/JavaScript"),
    JS=pdf.make_stream(b'this.getField("open_js").value = "OPEN_RAN";'),
))

pdf.save("pdf/probe_pdfium.pdf")
print("wrote pdf/probe_pdfium.pdf")
print("expect: open_js shows OPEN_RAN if document JS runs")
print("expect: btn_js shows BUTTON_RAN if widget JS runs")
print("both PENDING means PDFium ran no JavaScript at all")
