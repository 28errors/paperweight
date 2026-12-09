"""Build the retrieval index and printed text for the RFC 9110 edition of the PDF.

Why a third builder rather than a flag on the other two: RFCs have no chapters, no stories and
no paragraphs worth trusting. What they do have is numbered sections, and a section number is
a far better citation than a page number for a specification. So the unit here is the section,
and the passage carries both its section id and its position within that section.

Two things this script has to get right or the document lies:

  * **Headers and footers must go.** Every RFC page carries the same three lines and a page
    number. Left in, they dominate the term frequencies ("RFC" and "9110" would score highest
    on every query) and they print as noise on every page.
  * **A passage must not straddle two sections.** Quoting half of section 3.2 and half of 3.3
    under one citation would be a false citation, which defeats the point.

The gate threshold is tuned separately (eval/tune_docqa.py); this only produces the corpus.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
RFC = ROOT / "data" / "rfc" / "rfc9110.txt"

WORD_RE = re.compile(r"[a-z0-9]+|[^a-z0-9 ]")

# "3.2.  Status Codes", "1.  Introduction", "15.5.5.  404 Not Found", "A.1.  Foo"
# The title may begin with a digit: every status-code section in RFC 9110 is titled
# "404 Not Found", "206 Partial Content" and so on. Requiring an initial capital silently
# dropped all of section 15, which is the most-asked-about part of the document.
HEAD_RE = re.compile(r"^(?:(?:Appendix\s+)?([A-Z]|\d+(?:\.\d+)*))\.?\s{1,}([A-Za-z0-9][^\n]{0,80})$")

# Page furniture. Anchored loosely because hyphenation and the exact author list vary.
NOISE_RE = re.compile(
    r"^\s*(?:"
    r"RFC 9110\b|"
    r"Fielding, et al\.|"
    r"Internet Engineering Task Force|"
    r"Request for Comments:|"
    r"STD: 97|Obsoletes:|Updates:|Category:|ISSN:|"
    r"\[Page \d+\]"
    r")",
    re.I,
)


def strip_furniture(raw: str) -> str:
    """Remove form feeds, running headers, footers and page numbers."""
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    for line in raw.split("\n"):
        line = line.replace("\x0c", "")
        if NOISE_RE.match(line):
            continue
        # A bare "[Page 12]" can share its line with a section heading boundary.
        line = re.sub(r"\s*\[Page \d+\]\s*$", "", line)
        # The three-column footer renders the page number on its own line region.
        if re.fullmatch(r"\s*\d{1,4}\s*", line) and len(line.strip()) <= 4:
            # Bare page numbers are indistinguishable from list markers, but RFC body text is
            # indented, so only treat an unindented bare integer as furniture.
            continue
        out.append(line.rstrip())
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sections(text: str) -> list[dict]:
    """Section id, title and body. Anything before the first heading is front matter."""
    sections: list[dict] = []
    cur = {"id": "front", "title": "Front matter", "lines": []}
    for line in text.split("\n"):
        m = HEAD_RE.match(line.strip())
        # A heading is unindented and has a title; body lines are indented, so this is safe.
        if m and not line.startswith("   ") and len(m.group(2).split()) >= 1:
            if cur["lines"]:
                sections.append(cur)
            cur = {"id": m.group(1), "title": m.group(2).strip(), "lines": []}
            continue
        cur["lines"].append(line)
    if cur["lines"]:
        sections.append(cur)
    return sections


def clean_body(lines: list[str]) -> str:
    body = "\n".join(lines)
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def chunk_section(body: str, words: int) -> list[str]:
    """Pack paragraphs into passages of about `words`, never crossing a paragraph boundary
    more than necessary and never padding a short final passage."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    pieces: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            pieces.append(" ".join(buf).strip())
            buf.clear()

    for para in paras:
        toks = para.split()
        if not toks:
            continue
        if len(toks) > words * 2:
            flush()
            for i in range(0, len(toks), words):
                piece = " ".join(toks[i:i + words])
                if len(piece.split()) >= words // 2:
                    pieces.append(piece)
            continue
        buf.extend(toks)
        if len(buf) >= words:
            flush()
    flush()
    return [p for p in pieces if p]


def tokenise(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=110,
                    help="target words per passage; 110 leaves ~140 of a 256 ctx for output")
    ap.add_argument("--min-words", type=int, default=25,
                    help="drop fragments shorter than this, they retrieve badly")
    ap.add_argument("--max-passages", type=int, default=900)
    args = ap.parse_args()

    if not RFC.exists():
        raise SystemExit(f"missing {RFC}; download rfc9110.txt first")

    raw = RFC.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    text = strip_furniture(raw)
    sections = split_sections(text)
    print(f"parsed {len(sections)} sections from {len(raw):,} bytes")

    passages: list[dict] = []
    for sec in sections:
        body = clean_body(sec["lines"])
        # Only genuinely empty sections are skipped here. Status-code subsections are often a
        # single sentence ("402 Payment Required" is barely longer than its heading) and a
        # section-level length cut silently removed 15.6.1 and 15.5.3 from the document.
        if len(body.split()) < 8:
            continue
        chunks = chunk_section(body, args.words)
        if not chunks:
            continue
        # A short normative subsection is still the answer. "500 Internal Server Error" is one
        # 22-word sentence, and dropping it removed the most-asked-about status code from the
        # corpus entirely. Filter short fragments only when they are not a section's whole body.
        keep = [c for c in chunks if len(c.split()) >= args.min_words]
        if not keep:
            keep = [max(chunks, key=lambda c: len(c.split()))]
        for i, piece in enumerate(keep):
            passages.append({
                "text": piece,
                "book": f"sec {sec['id']}",
                "para": i,
                "title": sec["title"],
            })
            if len(passages) >= args.max_passages:
                break
        if len(passages) >= args.max_passages:
            break

    df: collections.Counter[str] = collections.Counter()
    for p in passages:
        df.update(set(tokenise(p["text"])))

    vocab = sorted(df)
    index = {
        "vocab": vocab,
        "df": [df[t] for t in vocab],
        "passages": passages,
        "n_passages": len(passages),
        "avg_words": round(sum(len(p["text"].split()) for p in passages) / len(passages), 2),
        "source": "RFC 9110, HTTP Semantics (IETF, freely redistributable)",
    }
    (OUT / "index.json").write_text(json.dumps(index, indent=0), encoding="utf-8")

    # One printed unit per passage, carrying book and para so the builder can record the page
    # each passage actually lands on. Sections span pages, so a page per section would cite
    # a page the quote is not on.
    full_text = [{"book": p["book"], "para": p["para"], "title": p["title"], "text": p["text"]}
                 for p in passages]
    (OUT / "fulltext.json").write_text(json.dumps(full_text), encoding="utf-8")

    summary = {
        "passages": len(passages),
        "sections_used": len({p["book"] for p in passages}),
        "distinct_terms": len(vocab),
        "avg_words_per_passage": index["avg_words"],
        "total_chars": sum(len(p["text"]) for p in passages),
        "source": index["source"],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))

    print(f"\nindex json {len(json.dumps(index))/1024:.0f} KiB")
    print(f"prose      {summary['total_chars']:,} chars "
          f"-> ~{summary['total_chars']/(92*62):.0f} printed pages")
    print("\nsample passages:")
    for p in passages[:4]:
        print(f"  {p['book']} #{p['para']} [{p['title'][:34]}] {p['text'][:70]}...")

    # A quick sanity check that furniture is gone: these terms should not dominate.
    for bad in ("rfc", "9110", "page"):
        if bad in df:
            print(f"  note: '{bad}' appears in {df[bad]} of {len(passages)} passages")


if __name__ == "__main__":
    main()
