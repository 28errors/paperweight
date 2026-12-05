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
    c.acroForm.pushbutton(
        name="go", caption="Complete", tooltip="Run the model",
        x=lm + prompt_rect[2] + 8 * mm, y=prompt_rect[1] + 4 * mm,
        width=34 * mm, height=9 * mm, fontSize=10,
        # /A javascript action: this is what Acrobat runs on click.
        onClick=f"ppwGo({max_new})",
    )

    y = prompt_rect[1] - 8 * mm
    c.setFont("Helvetica-Bold", 9)
    c.drawString(lm, y, "Completion")
    y -= 4 * mm
    c.acroForm.textfield(
        name="output", tooltip="Model output",
        x=lm, y=y - 34 * mm, width=w - 2 * lm, height=34 * mm,
        borderWidth=1, fontSize=11, value="",
        fieldFlags="multiline readonly",
    )
    y = y - 40 * mm
    c.setFont("Helvetica-Bold", 9)
    c.drawString(lm, y, "Diagnostics")
    y -= 4 * mm
    c.acroForm.textfield(
        name="diag", tooltip="Status",
        x=lm, y=y - 20 * mm, width=w - 2 * lm, height=20 * mm,
        borderWidth=1, fontSize=7, value="not run",
        fieldFlags="multiline readonly",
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
                     f"paperweight — int8 weights, base64 — page {page_no}")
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
function ppwField(n) {{ return this.getField(n); }}
function ppwErr(m) {{ try {{ ppwField('diag').value = String(m); }} catch (e) {{}} }}
function ppwInit() {{
  try {{
    PPWENGINE = PPW.buildEngine('PPW_B64 = \\'' + PPW_B64 + '\\'');
  }} catch (e) {{ ppwErr('init: ' + e); }}
}}
function ppwGo(n) {{
  if (!PPWENGINE) {{ ppwErr('engine not initialised'); return; }}
  try {{
    var p = ppwField('prompt').value || '';
    var t0 = new Date().getTime();
    var r = PPWENGINE.generate(p, n || PPWMAXNEW || 40, 1);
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
        pdf.save(out, linearize=False)


    return {"pdf": str(out), "pages": page_no - 1, "b64_rows": len(rows),
            "b64_bytes": len(b64), "kernel_bytes": len(kjs),
            "pdf_bytes": out.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(OUT / "weights.js"))
    ap.add_argument("--kernel", default=str(OUT / "kernel.js"))
    ap.add_argument("--out", default=str(OUT / "paperweight.pdf"))
    ap.add_argument("--max-new", type=int, default=40)
    args = ap.parse_args()
    info = build(Path(args.weights), Path(args.kernel), Path(args.out), args.max_new)
    (OUT / "build_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
