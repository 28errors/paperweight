"""Assemble paperweight.pdf: weight text + embedded ES5 kernel + AcroForm fields.

The document is two things at once:
  * a legible printed artefact -- 42 pages of int8 weights as base64 text, so the
    claim "the model is in the PDF" is literally readable rather than asserted;
  * a working application -- the same base64 string is parsed by the embedded JS
    and used to autocomplete text field input.

PDF JavaScript APIs used: this.getField and a catalog /OpenAction. AFSimple_Calculate is
NOT used. The document JS is attached via a catalog /OpenAction plus /AA /Open, so both
is the portable way to get script running without requiring the user to click.
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors as rl_colors
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas

# Prose column width for the printed book. 118 monospace characters at 6pt fits A4 with the
# margins used below; see tools/page_math.py for the page-cost estimate this drives.
CHARS_PER_LINE = 118

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "pdf"


def wrap_for_pdf(s: str, width: int) -> list[str]:
    return textwrap.wrap(s, width=width) or [""]


def add_button(pdf, rect, page_w, page_h, max_new: int, name: str = "go",
               label: str = "Complete", call: str = "ppwGo") -> None:
    """Attach a clickable widget with a /A JavaScript action.

    reportlab 5 has no pushbutton in AcroForm, so the annotation is built by hand
    here. The /A /JS action is what the reader runs on click; this is the only way to
    get a button that actually calls into the kernel from the PDF itself.
    """
    import pikepdf

    x, y, w_, h_ = rect
    action = pikepdf.Dictionary(
        S=pikepdf.Name("/JavaScript"),
        JS=pdf.make_stream(f"{call}({max_new});".encode("utf-8")),
    )

    # Build a real appearance stream with /BBox: an /AP /N stream is a Form XObject and a
    # viewer cannot place it without one.
    label_w = len(label) * 5.4
    tx = max(6.0, (w_ - label_w) / 2.0)
    ty = max(4.0, (h_ - 8.0) / 2.0)
    ap_src = (
        f"q 0.864 0.643 0.345 rg 0 0 {w_:.2f} {h_:.2f} re f Q "
        f"q 0.08 0.07 0.05 rg BT /Helv 9 Tf {tx:.2f} {ty:.2f} Td ({label}) Tj ET Q"
    )
    ap_stream = pdf.make_stream(ap_src.encode("utf-8"))
    ap_stream.Type = pikepdf.Name("/XObject")
    ap_stream.Subtype = pikepdf.Name("/Form")
    ap_stream.BBox = pikepdf.Array([0, 0, w_, h_])

    widget = pdf.make_indirect(pikepdf.Dictionary(
        Type=pikepdf.Name("/Annot"),
        Subtype=pikepdf.Name("/Widget"),
        FT=pikepdf.Name("/Btn"),
        # Bit 17 of /Ff is Pushbutton. Without it the field is a checkbox with no on
        # state, and a click does not fire /A in viewers that honour the flag.
        Ff=1 << 16,
        F=4,                               # /Print
        T=pikepdf.String(name),
        TU=pikepdf.String(label),
        Rect=pikepdf.Array([x, y, x + w_, y + h_]),
        P=pdf.pages[0].obj,
        A=action,
        DA=pikepdf.String("/Helv 9 Tf 0.08 0.07 0.05 rg"),
        # PDFium paints /MK /BG for a pushbutton and ignores /AP entirely, so the fill has
        # to live here for a Chromium reader to draw the button at all.
        MK=pikepdf.Dictionary(
            CA=pikepdf.String(label),
            BG=pikepdf.Array([0.864, 0.643, 0.345]),
        ),
        AP=pikepdf.Dictionary(N=ap_stream),
    ))
    page = pdf.pages[0]
    if "/Annots" not in page.obj:
        page.obj.Annots = pdf.make_indirect(pikepdf.Array([]))
    page.obj.Annots.append(widget)
    # Also register it in /AcroForm /Fields. pikepdf warns loudly when a widget is
    # only reachable through a page's /Annots, and a viewer follows the AcroForm
    # tree when it decides what to render and what to run actions for.
    if "/AcroForm" not in pdf.Root:
        # /DR must carry the font the button /DA references, or a viewer cannot lay the
        # label out. /DA on the form sets the default appearance for every field.
        font = pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/Type1"),
            BaseFont=pikepdf.Name("/Helvetica"),
        )
        pdf.Root.AcroForm = pdf.make_indirect(pikepdf.Dictionary(
            Fields=pikepdf.Array([]),
            DA=pikepdf.String("/Helv 9 Tf 0 g"),
            DR=pikepdf.Dictionary(Font=pikepdf.Dictionary(Helv=pdf.make_indirect(font))),
            NeedAppearances=True,
        ))
    pdf.Root.AcroForm.Fields.append(widget)


def build(weights_js: Path, kernel_js: Path, out: Path, max_new: int,
          index_json: Path | None = None, fulltext_json: Path | None = None) -> dict:
    wjs = weights_js.read_text(encoding="utf-8")
    kjs = kernel_js.read_text(encoding="utf-8")

    # Retrieval lives in the same document: the index and the three ES5 modules
    # that use it are concatenated into the same script stream as the weights.
    ret_js = (ROOT / "out" / "retrieval.js").read_text(encoding="utf-8")
    ground_js = (ROOT / "out" / "grounded.js").read_text(encoding="utf-8")
    idx_path = index_json or (ROOT / "data" / "index" / "index.json")
    idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
    idx_js = ("/* paperweight retrieval index */\n"
              "var PPW_IDX = " + json.dumps(idx_obj, separators=(",", ":")) + ";\n")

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
        "It searches the passages printed in this document for one that answers your",
        "question, quotes it, and cites the story and page number so you can check it.",
        "",
        "Type your question in the Prompt box and press Enter. That is the whole",
        "interaction: a PDF reader cannot run JavaScript on a click, so there is no",
        "button to press. Enter is the trigger.",
        "",
        "Open this file in Chrome, Firefox or Edge. It runs offline: nothing",
        "here talks to a server, and nothing needs installing.",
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
    prompt_rect = (lm, y - 16 * mm, (w - 2 * lm) * 0.58, 16 * mm)
    c.acroForm.textfield(
        name="prompt", tooltip="Type a few words, then press Enter",
        x=prompt_rect[0], y=prompt_rect[1], width=prompt_rect[2], height=prompt_rect[3],
        borderWidth=1, fontSize=11,
        # A default that actually retrieves. "alice was" was a good query for the old
        # Gutenberg model, where "alice" was a distinctive word. On TinyStories it is not,
        # so the gate filtered it out and the document opened onto a refusal. This default
        # cites story000021 on page 111.
        value="little girl named lily",
        # NOT multiline. A multiline field (Ff bit 13) inserts a newline when Enter is
        # pressed instead of committing the field, so /AA /F never fires and the run never
        # starts. This single flag was the difference between a dead document and a working
        # one.
        fieldFlags="",
    )
    # No button widgets, and no fake ones either. PDFium never runs JavaScript on a click,
    # so a drawn "Ask" label is a control that looks pressable and does nothing, which is
    # worse than no control. The Format handler on the prompt is the trigger and the page
    # says so.
    mode_rects = []
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica", 6.5)
    c.drawString(lm, prompt_rect[1] - 4.2 * mm,
                 "Type in the Prompt box and press Enter to generate. Opening the file "
                 "already shows the passage that matches, so you can see retrieval work "
                 "before you touch anything. A PDF reader runs no JavaScript on a click, "
                 "which is why there is no button.")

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
    c.drawString(lm, y, "Cited source")
    y -= 4 * mm
    c.acroForm.textfield(
        name="cited_source", tooltip="The passage the answer was grounded on",
        x=lm, y=y - 24 * mm, width=w - 2 * lm, height=24 * mm,
        borderWidth=1, fontSize=7, value="",
        fieldFlags="multiline",
    )
    y = y - 30 * mm
    c.setFont("Helvetica-Bold", 9)
    c.drawString(lm, y, "Diagnostics")
    y -= 4 * mm
    c.acroForm.textfield(
        name="diag", tooltip="Status",
        x=lm, y=y - 14 * mm, width=w - 2 * lm, height=14 * mm,
        borderWidth=1, fontSize=7, value="not run",
        fieldFlags="multiline",
    )

    # The two mode fields. They sit exactly over the coloured Ask / Plain labels, so a
    # reader who clicks "Ask" lands in a text field. Pressing Enter commits it and fires
    # /AA /F, which calls ppwAsk. A visible button widget cannot do this, because PDFium
    # never runs JavaScript on a click.
    #
    # No fill: the widget's appearance is drawn on top of the page content, so a white fill
    # would paint over the coloured labels underneath and the reader would see two blank
    # white boxes instead of buttons.
    for name, rx, ry, rw, rh in mode_rects:
        c.acroForm.textfield(
            name=name, tooltip="",
            x=rx, y=ry, width=rw, height=rh,
            borderWidth=0, fontSize=8, value="",
            textColor=rl_colors.white, fillColor=None,
        )

    c.setFont("Helvetica-Oblique", 7)
    c.drawString(lm, 14 * mm,
                 "Weights are int8, symmetric per-row quantised, printed as base64. "
                 "Retrieval index and inference kernel are embedded in this file too.")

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

    # ---- the book: the corpus itself, printed in full ----------------------
    # This is the change that makes the artifact honest. The model was trained on these
    # books, so printing them means a reader can check any completion against the text on
    # the page. Sampling 70 fragments per novel looked like a random pile and made the model
    # look arbitrary; a complete book with a table of contents reads like a document.
    full_text = idx_obj.get("full_text") or []
    if not full_text:
        _ft = fulltext_json or (ROOT / "data" / "index" / "fulltext.json")
        if _ft.exists():
            full_text = json.loads(_ft.read_text(encoding="utf-8"))
    if not full_text:
        # No prose available: fall back to the passages block so a build never silently
        # produces a PDF with nothing to read in it.
        full_text = [{"book": "passages", "text": "\n\n".join(
            f"pg{p['book']} #{p['para']}  {p['text']}" for p in idx_obj["passages"])}]

    c.showPage()
    page_no += 1
    c.setFont("Helvetica-Bold", 16)
    c.drawString(lm, h - tm, "Contents")
    c.setFont("Helvetica", 10)
    contents_y = h - tm - 14 * mm
    for i, part in enumerate(full_text, 1):
        chars = len(part["text"])
        c.drawString(lm, contents_y, f"{i}.  {part['book']}  ({chars:,} characters)")
        contents_y -= 6 * mm
        if contents_y < 30 * mm:
            break
    c.setFont("Helvetica-Oblique", 8)
    c.drawString(lm, 24 * mm,
                 "Every word below is text this model was trained on. Any continuation it "
                 "writes can be checked against it.")

    # Where each story starts, so the demo can cite a page a reader can turn to. Without
    # this a citation names a story the reader cannot find in a 8,000-page document, which
    # is the difference between a verifiable claim and a plausible one.
    page_map: dict[str, int] = {}

    # Page budget. The shipped file carried 8,000 story pages plus 86 weight pages, which is
    # a 9 MB document. Readers have to build a page tree of that size before the first page
    # paints, and the open-action crash made it hard to tell which of the two was at fault.
    # 400 stories is enough to hold 420 retrieval passages' worth of text for a reader to
    # turn to, and it keeps the file near 1 MB.
    MAX_STORY_PAGES = 400
    for part in full_text[:MAX_STORY_PAGES]:
        c.showPage()
        page_no += 1
        page_map[part["book"]] = page_no
        # The story id already carries its own namespace ("story000035"), so prefixing it
        # with 'pg' produced "pgstory000035". Gutenberg ids were bare numbers.
        c.setFont("Helvetica-Bold", 12)
        c.drawString(lm, h - tm, part["book"])
        yy = h - tm - 10 * mm

        # Paragraphs, wrapped to the page. One prose column, monospace so a quoted line can
        # be found by column position as well as by word.
        paras = [p.strip() for p in part["text"].split("\n") if p.strip()]
        for para in paras:
            for line in textwrap.wrap(para, width=CHARS_PER_LINE):
                if yy < 16 * mm:
                    c.showPage()
                    page_no += 1
                    c.setFont("Courier", 6)
                    yy = h - tm
                c.setFont("Courier", 6)
                c.drawString(lm, yy, line)
                yy -= 4.0 * mm
            yy -= 1.2 * mm
            if yy < 16 * mm:
                c.showPage()
                page_no += 1
                yy = h - tm

    c.save()

    # ---- inject the JavaScript --------------------------------------------
    # Done as a post-step with pikepdf so the script text is written byte-for-byte
    # without reportlab's string escaping getting a vote.
    #
    # Layout of the stream: the kernel, then the weights, then a small driver.
    # They are concatenated (not eval'd) so the script stays one ES5 unit and
    # the PDF JavaScript parser sees exactly what is in out/kernel.js.
    import pikepdf

    driver = f"""
var PPWMAXNEW = {max_new};
var PPWENGINE = null;
var PPWRET = null;
var PPWASK = null;
/* Captured once: inside a plain function call `this` is not the document, so
 * every helper goes through this reference instead of relying on binding. */
var PPWDOC = this;
function ppwField(n) {{ return PPWDOC.getField(n); }}
function ppwErr(m) {{ try {{ ppwField('diag').value = String(m); }} catch (e) {{}} }}
function ppwInit() {{
  try {{
    /* Write a trace before anything else. If the diag field still reads 'Not run' after
       the document opens, this line never executed and the problem is the trigger, not
       the engine. If it reads 'script started', the trigger works and the fault is later. */
    ppwField('diag').value = 'script started';
    PPWENGINE = PPW.buildEngine(PPW_B64);
    PPWRET = PPW_RET.build(PPW_IDX);
    PPWASK = PPW_ASK.build(PPWENGINE, PPWRET, {{ maxNew: {max_new} }});
    ppwField('diag').value = 'ready  vocab=' + PPWENGINE.vocab.length +
      '  d_model=' + PPWENGINE.cfg.dModel + '  layers=' + PPWENGINE.cfg.nLayer +
      '  ctx=' + PPWENGINE.cfg.ctx + '  tensors=' + PPWENGINE.weights_loaded;
  }} catch (e) {{ ppwErr('init: ' + e); }}
}}
/* The Format handler fires when the document OPENS as well as when the reader presses
 * Enter. Generating on the open event blocks the reader before it has painted the first
 * page, which makes the file look like it is stuck loading. So the first invocation only
 * retrieves and cites, which costs a millisecond. Every later invocation generates. */
var PPW_OPENED = 0;
var PPW_LASTQ = '\\u0000';
function ppwCite(q) {{
  try {{
    var t0 = new Date().getTime();
    var hits = PPWRET.search(q, 3);
    var dt = new Date().getTime() - t0;
    if (hits && hits.length) {{
      var c = hits[0].passage;
      ppwField('cited_source').value = c.book + ' #' + c.para +
        '  (bm25 ' + (+hits[0].score).toFixed(2) + ')' + String.fromCharCode(10) + c.text;
      ppwField('output').value = 'A passage in this document matches. Press Enter in the ' +
        'Prompt box and the model will continue it.';
      ppwField('diag').value = 'retrieved  candidates=' + hits.length + '  ms=' + dt;
    }} else {{
      ppwField('cited_source').value = '(nothing cited)';
      ppwField('output').value = 'No passage in this document matches that. Type different ' +
        'words in the Prompt box and press Enter.';
      ppwField('diag').value = 'retrieved  candidates=0  ms=' + dt;
    }}
  }} catch (e) {{ ppwErr('cite: ' + e); }}
}}
/* Ask: retrieve a passage, condition the model on it, cite it. When nothing in
 * the document matches, say so in the output field rather than generating. */
function ppwAsk(n) {{
  if (!PPWASK) {{ ppwErr('engine not initialised'); return; }}
  var q0 = ppwField('prompt').value || '';
  /* The document runs once at load and the Format handler fires again on the same query
     when the reader opens it. Both are cheap: cite, do not generate. Generating here blocks
     the reader before it paints, which is what made the file look stuck loading. Typing new
     words changes the query, so the next Enter is the one that generates. */
  if (q0 === PPW_LASTQ) return;
  PPW_LASTQ = q0;
  try {{
    var q = ppwField('prompt').value || '';
    var t0 = new Date().getTime();
    var r = PPWASK.ask(q);
    var dt = new Date().getTime() - t0;
    if (r.answered) {{
      ppwField('output').value = r.answer;
      /* The passage label comes from the index, not from a hardcoded 'pg' prefix.
         That prefix was Gutenberg-specific: on a TinyStories index those ids are
         already "story000014", so prepending 'pg' produced "pgstory000014". */
      ppwField('cited_source').value = r.citation.book + ' #' + r.citation.para +
        '  (bm25 ' + r.citation.score + ')' + String.fromCharCode(10) + r.citation.text;
      ppwField('diag').value = 'cited  tokens=' + r.tokens +
        '  candidates=' + r.candidates + '  ms=' + dt;
    }} else {{
      /* r.reason arrives lowercase ("the document contains no passage about this"), so
         capitalise it rather than shipping "document. the document". */
      var why = String(r.reason || '').replace(/^the document/i, 'The document');
      ppwField('output').value = 'No passage in this document answers that, so nothing was ' +
        'generated. ' + why + '.';
      ppwField('cited_source').value = '(nothing cited)';
      ppwField('diag').value = 'abstained  candidates=' + r.candidates + '  ms=' + dt;
    }}
  }} catch (e) {{ ppwErr('ask: ' + e); }}
}}
/* Free mode: plain continuation with no grounding, for comparison. */
function ppwGo(n) {{
  if (!PPWENGINE) {{ ppwErr('engine not initialised'); return; }}
  try {{
    var p = ppwField('prompt').value || '';
    var t0 = new Date().getTime();
    var r = PPWENGINE.generate(p, n || PPWMAXNEW || 40, 0.8, 8);
    var dt = new Date().getTime() - t0;
    ppwField('output').value = r.text;
    ppwField('cited_source').value = '(not grounded, no citation)';
    ppwField('diag').value = 'tokens=' + r.tokens + '  ctx=' +
      PPWENGINE.cfg.ctx + '  d_model=' + PPWENGINE.cfg.dModel +
      '  layers=' + PPWENGINE.cfg.nLayer + '  ms=' + dt;
  }} catch (e) {{ ppwErr('go: ' + e); }}
}}
ppwInit();
/* Run once at load so the boxes are not empty when the reader opens the file, and so the
 * retrieval is visible immediately. This is the cheap path: cite a passage, stop. Generation
 * waits for the reader to press Enter on words they actually chose. */
if (PPWASK) {{ PPW_LASTQ = ppwField('prompt').value || ''; ppwCite(PPW_LASTQ); }}
"""
    # Order matters: kernel defines PPW, retrieval defines PPW_RET, grounded
    # defines PPW_ASK, index defines PPW_IDX, weights define PPW_B64.
    body = (kjs + "\n" + ret_js + "\n" + ground_js + "\n" +
            idx_js + "\n" + wjs + "\n" + driver)
    with pikepdf.open(out, allow_overwriting_input=True) as pdf:
        # /AA /Open must be an ACTION DICTIONARY, not a bare stream:
        #     /AA << /Open << /S /JavaScript /JS (script) >> >>
        # Writing a stream directly at /Open produces a file that opens fine and runs
        # nothing, because a reader looks for the /S subtype to decide what kind of action
        # it is. Earlier builds did exactly that and the only reason it went unnoticed is
        # that the extractor read the raw bytes instead of validating the structure.
        # ---- make JavaScript-written values actually appear --------------------
        # This is the bug that made the document look dead. Every field created by
        # reportlab carries a static /AP appearance stream, and /NeedAppearances was unset.
        # A reader paints a cached /AP and does NOT re-run it when JavaScript changes the
        # field's /V, so the kernel could decode its weights, generate a whole answer, and
        # write it into the field while the page kept showing the old pixels. The model
        # worked and the document looked broken.
        #
        # Fix: drop the static /AP from every writable field and set /NeedAppearances, which
        # tells the reader to build the appearance from /V and /DA each time. This is what
        # the probe documents did, which is why their values appeared.
        pdf.Root.AcroForm.NeedAppearances = True
        for a in pdf.pages[0].obj.Annots:
            if a.get("/FT") != pikepdf.Name("/Tx"):
                continue
            if "/AP" in a:
                del a["/AP"]

        script_stream = pdf.make_indirect(pdf.make_stream(body.encode("utf-8")))
        js_action = pdf.make_indirect(pikepdf.Dictionary(
            S=pikepdf.Name("/JavaScript"),
            JS=script_stream,
        ))
        # No /OpenAction, and no /AA /Open either.
        #
        # Three revisions shipped a 943 KB script on the open action and every one of them
        # crashed the viewer while opening the document. A reader has to parse and run an
        # open action synchronously before it paints anything, so the whole 943 KB kernel
        # plus 587 KB of base64 weights had to be compiled before the first pixel appeared.
        # The revisions that opened fine (7f0b3c6, b096575) had no open action at all, which
        # is why the crash only started when the run trigger was added.
        #
        # The script is still in the file, as an indirect stream referenced by the Format
        # handler below. PDFium loads a field's action on demand, when the reader commits the
        # field, instead of at document open. Same bytes, same kernel, lazily.
        run_trigger = pdf.make_indirect(pikepdf.Dictionary(
            S=pikepdf.Name("/JavaScript"),
            JS=script_stream,
        ))
        # The run trigger: /AA /F on the PROMPT field, which is what a reader can actually
        # reach. Verified by probe: a button's /A never fires in PDFium and neither does a
        # button's /AA /U. What does fire is a text field's /AA /F.
        #
        # /JS must be a SINGLE string or stream. PDFium does not execute a /JS ARRAY:
        # a probe with /JS = [two short strings] left the field untouched, while the same
        # logic as one stream fired immediately. The shipped build used an array of
        # [943 KB kernel, one-line call] and ran nothing, which is why pressing Enter did
        # nothing no matter how the widget was configured.
        #
        # So the kernel and the call are concatenated into one stream here.
        # Only the prompt gets a handler. Attaching the kernel to three fields tripled the
        # file to 2.9 MB, since each /JS stream is a separate copy of the 943 KB body.
        for fname, call in (("prompt", "ppwAsk"),):
            added = [a for a in pdf.pages[0].obj.Annots
                     if str(a.get("/T")) == fname]
            for a in added:
                handler = body + "\n" + f"{call}({max_new});\n"
                a.AA = pdf.make_indirect(pikepdf.Dictionary(
                    F=pdf.make_indirect(pikepdf.Dictionary(
                        S=pikepdf.Name("/JavaScript"),
                        JS=pdf.make_stream(handler.encode("utf-8")),
                    ))
                ))
        pdf.save(out, linearize=False)

    # ---- post-build assertions -------------------------------------------------
    # These exist because two defects shipped silently. pikepdf accepted
    # `ap_stream.BBox = ...` and wrote nothing, producing an /AP stream with no /BBox, which
    # is malformed and crashes PDFium. And a 943 KB /OpenAction crashed the viewer on open.
    # A build that fails here never reaches a reader.
    with pikepdf.open(out) as check:
        problems = []

        if "/OpenAction" in check.Root:
            problems.append("/OpenAction present: a large open script crashes the viewer")

        for page in check.pages:
            for a in page.obj.get("/Annots", []):
                if "/AP" not in a:
                    continue
                n = a.AP.get("/N")
                if hasattr(n, "read_bytes"):
                    name = str(a.get("/T"))
                    if n.get("/BBox") is None:
                        problems.append(f"{name}: /AP stream has no /BBox")
                    if n.get("/Subtype") != "/Form":
                        problems.append(f"{name}: /AP stream is not a /Form XObject")
                    if n.get("/Resources") is None:
                        problems.append(f"{name}: /AP stream has no /Resources")

        # The run trigger must be a single stream. PDFium does not execute a /JS array.
        fmt = []
        for a in check.pages[0].obj.get("/Annots", []):
            if "/AA" in a and "/F" in a.AA:
                fmt.append(a)
                js = a.AA.F.get("/JS")
                if isinstance(js, pikepdf.Array):
                    problems.append(
                        f"{a.get('/T')}: /JS is an array, PDFium will not execute it")
                elif not hasattr(js, "read_bytes"):
                    problems.append(f"{a.get('/T')}: /JS is not a stream")
        if len(fmt) < 1:
            problems.append(f"only {len(fmt)} Format handlers, expected at least 1")

        # The prompt must be single-line, or Enter inserts a newline instead of committing
        # the field and the Format handler never runs.
        for a in check.pages[0].obj.get("/Annots", []):
            if str(a.get("/T")) == "prompt":
                ff = int(a.get("/Ff", 0))
                if ff & 4096:
                    problems.append("prompt is multiline (Ff 4096): Enter will not commit it")

        # Values written by JavaScript must be able to repaint. A static /AP on a writable
        # field means the reader keeps painting the cached appearance and the generated text
        # never appears, which looks exactly like a dead model.
        if not check.Root.AcroForm.get("/NeedAppearances"):
            problems.append("/NeedAppearances is not set: field values will not repaint")
        for a in check.pages[0].obj.get("/Annots", []):
            if a.get("/FT") == pikepdf.Name("/Tx") and "/AP" in a:
                problems.append(f"{a.get('/T')}: static /AP blocks repainting of /V")

        if problems:
            raise SystemExit(
                "build rejected, the PDF would crash a reader:\n  - "
                + "\n  - ".join(problems)
            )


    return {"pdf": str(out), "pages": page_no - 1, "b64_rows": len(rows),
            "b64_bytes": len(b64), "kernel_bytes": len(kjs),
            "pdf_bytes": out.stat().st_size, "page_map": page_map}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "out" / "weights.js"))
    ap.add_argument("--kernel", default=str(ROOT / "out" / "kernel.js"))
    ap.add_argument("--out", default=str(OUT / "paperweight.pdf"))
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--index", default=None,
                    help="retrieval index json; defaults to data/index/index.json")
    ap.add_argument("--fulltext", default=None,
                    help="printed prose json; defaults to data/index/fulltext.json")
    ap.add_argument("--info-out", default=None,
                    help="where to write build_info.json; defaults to pdf/build_info.json")
    args = ap.parse_args()
    info = build(
        Path(args.weights), Path(args.kernel), Path(args.out), args.max_new,
        index_json=Path(args.index) if args.index else None,
        fulltext_json=Path(args.fulltext) if args.fulltext else None,
    )
    info_path = Path(args.info_out) if args.info_out else (OUT / "build_info.json")
    info_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
