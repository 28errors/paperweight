"""Which PDF form events does PDFium fire? One accumulating log, so one read answers it.

The previous probe wrote each event into its own field, which made the result depend on
reading six boxes correctly from a screenshot. This one has a single log field: every handler
appends its name, in the order the events actually fire. The final string is the answer, and
it also reveals ordering, which matters because a format/validate handler that runs after a
keystroke changes what a real app must do.

Handlers:
  open    catalog /OpenAction     appends  [open]
  key     field /AA /K            appends  [key]
  valid   field /AA /V            appends  [valid]
  format  field /AA /F            appends  [format]
  mouseup button /AA /U           appends  [up]
  action  button /A               appends  [action]

The log field has no /AP and NeedAppearances is true, so PDFium regenerates its appearance
from /V. Text appearing means the handlers genuinely ran.
"""
import pikepdf
from pikepdf import Dictionary, Name, String, Array

pdf = pikepdf.new()
page = pdf.add_blank_page(page_size=(470, 360))

font = pdf.make_indirect(Dictionary(
    Type=Name("/Font"), Subtype=Name("/Type1"), BaseFont=Name("/Helvetica")))
pdf.Root.AcroForm = pdf.make_indirect(Dictionary(
    Fields=Array([]),
    DA=String("/Helv 10 Tf 0 g"),
    DR=Dictionary(Font=Dictionary(Helv=font)),
    NeedAppearances=True,
))

page.obj.Contents = pdf.make_stream(
    b"BT /Helv 13 Tf 24 330 Td (PDFium form event log) Tj ET "
    b"BT /Helv 9 Tf 24 306 Td (type in the box below, then click a button) Tj ET "
    b"BT /Helv 9 Tf 24 205 Td (log) Tj ET "
    b"BT /Helv 8 Tf 24 96 Td (up = button AA U     action = button A) Tj ET"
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


def app(tag):
    """Append tag to the log field. Guarded so a missing field cannot throw."""
    return (
        'var f = this.getField("log"); '
        'if (f) { f.value = (f.value ? f.value + " " : "") + "%s"; }' % tag
    )


def js(expr):
    return Dictionary(S=Name("/JavaScript"), JS=pdf.make_stream(expr.encode()))


add("in_field", [24, 258, 440, 290], initial="",
    extra={"AA": Dictionary(
        K=js(app("[key]")),
        V=js(app("[valid]")),
        F=js(app("[format]")),
    )})

add("log", [24, 120, 440, 200], initial="", font_size=8)

MK = Dictionary(CA=String("BUTTON"), BG=Array([0.85, 0.62, 0.30]))


def button(name, rect, mode):
    ap = pdf.make_stream(b"q 0.85 0.62 0.30 rg 0 0 150 28 re f Q "
                         b"q 0.1 0.1 0.1 rg BT /Helv 10 Tf 44 9 Td (BUTTON) Tj ET Q")
    ap.Type = Name("/XObject")
    ap.Subtype = Name("/Form")
    ap.BBox = Array([0, 0, 150, 28])
    handler = js(app("[up]" if mode == "U" else "[action]"))
    d = dict(
        Type=Name("/Annot"), Subtype=Name("/Widget"),
        FT=Name("/Btn"), Ff=1 << 16, F=4,
        T=String(name), TU=String("BUTTON"),
        Rect=Array(rect), P=page.obj,
        DA=String("/Helv 10 Tf 0.1 0.1 0.1 rg"),
        MK=MK, AP=Dictionary(N=ap),
    )
    if mode == "A":
        d["A"] = handler
    else:
        d["AA"] = Dictionary(U=handler)
    w = pdf.make_indirect(Dictionary(**d))
    annots.append(w)
    pdf.Root.AcroForm.Fields.append(w)


button("btn_up", [24, 50, 174, 78], "U")
button("btn_a", [190, 50, 340, 78], "A")

page.obj.Annots = annots

pdf.Root.OpenAction = pdf.make_indirect(Dictionary(
    S=Name("/JavaScript"),
    JS=pdf.make_stream(app("[open]").encode()),
))

pdf.save("pdf/probe_events.pdf")
print("wrote pdf/probe_events.pdf")
print("read the 'log' field: whatever tags appear are the events that fired")
