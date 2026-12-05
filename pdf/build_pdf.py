"""Assemble paperweight.pdf: weight text + embedded ES5 kernel + AcroForm fields.

The document is two things at once:
  * a legible printed artefact -- 42 pages of int8 weights as base64 text, so the
    claim "the model is in the PDF" is literally readable rather than asserted;
  * a working application -- the same base64 string is parsed by the embedded JS
    and used to autocomplete text field input.

Acrobat-only APIs used: this.getField, /AA document-actions, AFSimple_Calculate is
NOT used. The document JS is attached via /AA /WC (will close) and /Open, which
is the portable way to get script running without requiring the user to click.
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "pdf"


def wrap_for_pdf(s: str, width: int) -> list[str]:
    return textwrap.wrap(s, width=width) or [""]


def add_button(pdf, rect, page_w, page_h, max_new: int) -> None:
    """Attach a clickable widget with a /A JavaScript action.

    reportlab 5 has no pushbutton in AcroForm, so the annotation is built by hand
    here. The /A /JS action is what Acrobat runs on click; this is the only way to
    get a button that actually calls into the kernel from the PDF itself.
    """
    import pikepdf

    x, y, w_, h_ = rect
    action = pikepdf.Dictionary(
        S=pikepdf.Name("/JavaScript"),
        JS=pdf.make_stream(f"ppwGo({max_new});".encode("utf-8")),
    )
    widget = pdf.make_indirect(pikepdf.Dictionary(
        Type=pikepdf.Name("/Annot"),
        Subtype=pikepdf.Name("/Widget"),
        FT=pikepdf.Name("/Btn"),
        F=4,                               # /Print
        T=pikepdf.String("go"),
        TU=pikepdf.String("Complete"),
        Rect=pikepdf.Array([x, y, x + w_, y + h_]),
        P=pdf.pages[0].obj,
        A=action,
        MK=pikepdf.Dictionary(CA=pikepdf.String("Complete")),
    ))
    page = pdf.pages[0]
    if "/Annots" not in page.obj:
        page.obj.Annots = pdf.make_indirect(pikepdf.Array([]))
    page.obj.Annots.append(widget)
    # Also register it in /AcroForm /Fields. pikepdf warns loudly when a widget is
    # only reachable through a page's /Annots, and Acrobat follows the AcroForm
    # tree when it decides what to render and what to run actions for.
    if "/AcroForm" not in pdf.Root:
        pdf.Root.AcroForm = pdf.make_indirect(pikepdf.Dictionary(
            Fields=pikepdf.Array([]), DA=pdf.make_stream(b"/Helv 0 Tf 0 g"),
        ))
    pdf.Root.AcroForm.Fields.append(widget)


def build(weights_js: Path, kernel_js: Path, out: Path, max_new: int) -> dict:
    wjs = weights_js.read_text(encoding="utf-8")
    kjs = kernel_js.read_text(encoding="utf-8")

    # Split the single long base64 line into printable rows. The JS side strips
    # whitespace inside the base64 string (see b64decode: `if v === undefined
    # continue`), so wrapping is free.
    b64 = wjs.split("PPW_B64 = '", 1)[1].split("'", 1)[0]
    rows = [b64[i:i + 92] for i in range(0, len(b64), 92)]

    c = rl_canvas.Canvas(str(out), pagesize=A4)
    w, h = A4
    lm, tm = 18 * mm, 20 * mm
    font = "Courier"
    size, lead = 6.0, 7.0
    mono_w = pdfmetrics.stringWidth("M" * 92, font, size)

    # ---- cover page -------------------------------------------------------
    c.setFont("Helvetica-Bold", 22)
    c.drawString(lm, h - tm - 10 * mm, "Paperweight")
    c.setFont("Helvetica", 10.5)
    y = h - tm - 22 * mm
    lines = [
        "A language model whose weights are printed in this document.",
        "",
        "The text field below autocompletes what you type. It is not calling a server:",
        "the weights on the following pages are decoded by JavaScript embedded in this",
        "same PDF, quantised int8, and run through a transformer forward pass inside",
        "your PDF reader.",
        "",
        "Type a few words, then click Complete. Requires Acrobat Reader or Acrobat Pro",
        "(PDF JavaScript does not run in Chrome, Firefox, or pdf.js).",
        "",
        f"Embedded weights: {len(rows)} rows of base64, {len(b64) // 1024} KiB",
        f"Kernel: {len(kjs)} bytes of ES5 JavaScript",
    ]
    for line in lines:
        c.drawString(lm, y, line)
        y -= 5.2 * mm

    # ---- form fields ------------------------------------------------------
    y -= 6 * mm
    c.setFont("Helvetica-Bold", 9)
    c.drawString(lm, y, "Prompt")
    y -= 6 * mm
    prompt_rect = (lm, y - 16 * mm, (w - 2 * lm) * 0.52, 16 * mm)
    c.acroForm.textfield(
        name="prompt", tooltip="Type a few words, e.g. 'alice was'",
        x=prompt_rect[0], y=prompt_rect[1], width=prompt_rect[2], height=prompt_rect[3],
        borderWidth=1, fontSize=11, value="alice was",
        fieldFlags="multiline",
    )
    # reportlab has no pushbutton, so it is drawn here and attached as a real
    # widget annotation with a /A JavaScript action further down.
    btn_rect = (lm + prompt_rect[2] + 8 * mm, prompt_rect[1] + 4 * mm,
                34 * mm, 9 * mm)
    c.setFillColorRGB(0.11, 0.31, 0.85)
    c.rect(btn_rect[0], btn_rect[1], btn_rect[2], btn_rect[3], stroke=0, fill=1)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 10)
    c.drawCentredString(btn_rect[0] + btn_rect[2] / 2, btn_rect[1] + 3.1 * mm, "Complete")
    c.setFillColorRGB(0, 0, 0)

    y = prompt_rect[1] - 8 * mm
    c.setFont("Helvetica-Bold", 9)
    c.drawString(lm, y, "Completion")
    y -= 4 * mm
    c.acroForm.textfield(
        name="output", tooltip="Model output",
        x=lm, y=y - 34 * mm, width=w - 2 * lm, height=34 * mm,
        borderWidth=1, fontSize=11, value="",
        fieldFlags="multiline",
    )
    y = y - 40 * mm
    c.setFont("Helvetica-Bold", 9)
    c.drawString(lm, y, "Diagnostics")
    y -= 4 * mm
    c.acroForm.textfield(
        name="diag", tooltip="Status",
        x=lm, y=y - 20 * mm, width=w - 2 * lm, height=20 * mm,
        borderWidth=1, fontSize=7, value="not run",
        fieldFlags="multiline",
    )

    c.setFont("Helvetica-Oblique", 7)
    c.drawString(lm, 14 * mm,
                 "Weights are int8, symmetric per-tensor quantised, printed as base64. "
                 "Second implementation of the forward pass: out/kernel.js.")

    # ---- weight pages ------------------------------------------------------
    c.showPage()
    per_page = 100
    page_no = 2
    for idx in range(0, len(rows), per_page):
        chunk = rows[idx:idx + per_page]
        c.setFont("Courier", size)
        c.drawString(lm - 4 * mm, h - tm + 4 * mm,
                     f"paperweight, int8 weights, base64, page {page_no}")
        yy = h - tm - 2 * mm
        for line in chunk:
            c.drawString(lm, yy, line)
            yy -= lead
        page_no += 1
        if idx + per_page < len(rows):
            c.showPage()

    c.save()

    # ---- inject the JavaScript --------------------------------------------
    # Done as a post-step with pikepdf so the script text is written byte-for-byte
    # without reportlab's string escaping getting a vote.
    #
    # Layout of the stream: the kernel, then the weights, then a small driver.
    # They are concatenated (not eval'd) so the script stays one ES5 unit and
    # Acrobat's parser sees exactly what is in out/kernel.js.
    import pikepdf

    driver = f"""
var PPWMAXNEW = {max_new};
var PPWENGINE = null;
/* Captured once: inside a plain function call `this` is not the document, so
 * every helper goes through this reference instead of relying on binding. */
var PPWDOC = this;
function ppwField(n) {{ return PPWDOC.getField(n); }}
function ppwErr(m) {{ try {{ ppwField('diag').value = String(m); }} catch (e) {{}} }}
function ppwInit() {{
  try {{
    PPWENGINE = PPW.buildEngine(PPW_B64);
  }} catch (e) {{ ppwErr('init: ' + e); }}
}}
function ppwGo(n) {{
  if (!PPWENGINE) {{ ppwErr('engine not initialised'); return; }}
  try {{
    var p = ppwField('prompt').value || '';
    var t0 = new Date().getTime();
    var r = PPWENGINE.generate(p, n || PPWMAXNEW || 40, 0.8, 8);
    var dt = new Date().getTime() - t0;
    ppwField('output').value = r.text;
    ppwField('diag').value = 'tokens=' + r.tokens + '  ctx=' +
      PPWENGINE.cfg.ctx + '  d_model=' + PPWENGINE.cfg.dModel +
      '  layers=' + PPWENGINE.cfg.nLayer + '  ms=' + dt;
  }} catch (e) {{ ppwErr('go: ' + e); }}
}}
ppwInit();
"""
    # weights.js declares PPW_B64; the kernel declares PPW. Order matters.
    body = kjs + "\n" + wjs + "\n" + driver
    with pikepdf.open(out, allow_overwriting_input=True) as pdf:
        pdf.Root.AA = pdf.make_indirect(
            pikepdf.Dictionary(Open=pdf.make_stream(body.encode("utf-8")))
        )
        add_button(pdf, btn_rect, w, h, max_new)
        pdf.save(out, linearize=False)


    return {"pdf": str(out), "pages": page_no - 1, "b64_rows": len(rows),
            "b64_bytes": len(b64), "kernel_bytes": len(kjs),
            "pdf_bytes": out.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "out" / "weights.js"))
    ap.add_argument("--kernel", default=str(ROOT / "out" / "kernel.js"))
    ap.add_argument("--out", default=str(OUT / "paperweight.pdf"))
    ap.add_argument("--max-new", type=int, default=120)
    args = ap.parse_args()
    info = build(Path(args.weights), Path(args.kernel), Path(args.out), args.max_new)
    (OUT / "build_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
