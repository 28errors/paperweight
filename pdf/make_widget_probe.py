"""Widget-level PDF JavaScript probe for PDFium (Chrome).

Document-level JS is confirmed: a catalog /OpenAction writes into a field and PDFium
repaints it. This probe answers the remaining question, whether widget JS fires, using the
two mechanisms that actually work in PDFium:

  1. keystroke handler /AA /K on a text field  - the DoomPDF input mechanism
  2. pushbutton /A with /MK /BG                - PDFium ignores /AP for buttons and paints
                                                 /MK /BG, so the fill must live there

Each writes into a field with no /AP, so a value appearing means the script genuinely ran.
"""
import pikepdf
from pikepdf import Dictionary, Name, String, Array

pdf = pikepdf.new()
page = pdf.add_blank_page(page_size=(460, 360))

font = pdf.make_indirect(Dictionary(
    Type=Name("/Font"), Subtype=Name("/Type1"), BaseFont=Name("/Helvetica")))
pdf.Root.AcroForm = pdf.make_indirect(Dictionary(
    Fields=Array([]),
    DA=String("/Helv 11 Tf 0 g"),
    DR=Dictionary(Font=Dictionary(Helv=font)),
    NeedAppearances=True,
))

page.obj.Contents = pdf.make_stream(
    b"BT /Helv 12 Tf 30 330 Td (PDFium widget JavaScript probe) Tj ET "
    b"BT /Helv 9 Tf 30 302 Td (type in the top field - its keystroke handler writes below) Tj ET "
    b"BT /Helv 9 Tf 30 205 Td (field key_out) Tj ET "
    b"BT /Helv 9 Tf 30 140 Td (field btn_out, written by the button) Tj ET"
)

annots = Array([])


def text_field(name, rect, initial="", extra=None):
    d = dict(
        Type=Name("/Annot"), Subtype=Name("/Widget"),
        FT=Name("/Tx"), F=4, T=String(name), TU=String(name),
        Rect=Array(rect), P=page.obj,
        DA=String("/Helv 11 Tf 0 g"),
        V=String(initial),
    )
    if extra:
        d.update(extra)
    w = pdf.make_indirect(Dictionary(**d))
    annots.append(w)
    pdf.Root.AcroForm.Fields.append(w)
    return w


# 1. keystroke source field
text_field("key_in", [30, 250, 430, 280], "",
           extra={"AA": Dictionary(K=Dictionary(
               S=Name("/JavaScript"),
               JS=pdf.make_stream(b'this.getField("key_out").value = "KEY_RAN";')))})

# 2. the two observation fields, deliberately with no /AP
text_field("key_out", [30, 173, 430, 201], "PENDING")
text_field("btn_out", [30, 108, 430, 136], "PENDING")

# 3. button whose fill lives in /MK /BG, because PDFium will not paint /AP for a button
ap_stream = pdf.make_stream(b"")
ap_stream.Type = Name("/XObject")
ap_stream.Subtype = Name("/Form")
ap_stream.BBox = Array([0, 0, 150, 30])

btn = pdf.make_indirect(Dictionary(
    Type=Name("/Annot"), Subtype=Name("/Widget"),
    FT=Name("/Btn"), Ff=1 << 16, F=4,
    T=String("btn"), TU=String("PRESS ME"),
    Rect=Array([30, 60, 180, 90]), P=page.obj,
    DA=String("/Helv 11 Tf 0.1 0.1 0.1 rg"),
    MK=Dictionary(CA=String("PRESS ME"),
                  BG=Array([0.85, 0.62, 0.30])),
    AP=Dictionary(N=ap_stream),
    A=Dictionary(S=Name("/JavaScript"),
                 JS=pdf.make_stream(
                     b'this.getField("btn_out").value = "BUTTON_RAN";')),
))
annots.append(btn)
pdf.Root.AcroForm.Fields.append(btn)

page.obj.Annots = annots

pdf.Root.OpenAction = pdf.make_indirect(Dictionary(
    S=Name("/JavaScript"),
    JS=pdf.make_stream(b'this.getField("key_out").value = "OPEN_RAN";'),
))

pdf.save("pdf/probe_widget.pdf")
print("wrote pdf/probe_widget.pdf")
