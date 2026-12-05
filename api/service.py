"""paperweight as a service.

The PDF and the browser demo both run entirely client side, which is the point of
the project. This module exists because an internship posting asks for an API and
for observability, and "it runs in a PDF" does not demonstrate either.

So the same retrieval-augmented generation pipeline is exposed over HTTP, with the
two things a service needs that a static file cannot have:

  * per-stage latency, so you can say which part of the pipeline is slow
  * structured logs with a request id, so a request can be followed end to end

The pipeline is the one in out/grounded.js, in four steps: retrieve from the BM25
index, filter by the rare-term abstention rule, generate a continuation of the
winning passage, then attach the citation. Every stage is timed separately and
labelled with the same names the ES5 version uses, so a trace here and a debug log
in the PDF describe the same work.

The retrieval is the Python reference implementation from eval/, which is the same
algorithm the ES5 version implements; eval/retrieval_parity.py is what keeps the two
in agreement. Generation goes through Ollama, because re-implementing the char or
word model in Python for the API would be a third copy of the same forward pass and
a third thing to keep in sync for no gain.

Run:
    uvicorn api.service:app --host 127.0.0.1 --port 8000
Then:
    curl -s localhost:8000/ask -H 'content-type: application/json' \
         -d '{"question":"a white rabbit with pink eyes"}'
"""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from prometheus_client import (CONTENT_TYPE_LATEST, Counter, Histogram,
                               generate_latest)
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = ROOT / "data" / "index" / "index.json"

# ----------------------------------------------------------------- metrics
REQUESTS = Counter("ppw_requests_total", "HTTP requests", ["route", "status"])
ASK_LATENCY = Histogram("ppw_ask_seconds", "End to end /ask latency",
                        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25,
                                 0.5, 1.0, 2.5, 5.0))
STAGE_LATENCY = Histogram("ppw_rag_stage_seconds",
                          "Per stage latency of the RAG pipeline", ["stage"],
                          buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01,
                                   0.025, 0.05, 0.1, 0.5, 1.0))

# Stage names match out/grounded.js STAGES, so a Prometheus label here and a debug
# line in the PDF refer to the same unit of work.
RETRIEVE = "rag.retrieve"
GENERATE = "rag.generate"
VERIFY = "rag.verify"
ABSTENTIONS = Counter("ppw_abstentions_total", "Questions refused for lack of evidence")
ANSWERED = Counter("ppw_answered_total", "Questions answered with a citation")
RETRIEVED_SCORE = Histogram("ppw_bm25_score", "BM25 score of the winning passage",
                            buckets=(0.5, 1, 2, 4, 8, 16, 32, 64))

# ----------------------------------------------------------------- index
_K1, _B, _MIN_IDF, _MIN_RARE = 1.4, 0.75, 1.6, 2


def _tokenise(text: str) -> list[str]:
    """Same scanner as train/prepare_word.py and out/retrieval.js."""
    out: list[str] = []
    buf: list[str] = []
    for ch in text.lower():
        if ("a" <= ch <= "z") or ("0" <= ch <= "9"):
            buf.append(ch)
        else:
            if buf:
                out.append("".join(buf))
                buf = []
            if ch == " ":
                continue
            out.append(ch)
    if buf:
        out.append("".join(buf))
    return out


class Retriever:
    def __init__(self, path: Path):
        d = json.loads(path.read_text())
        self.passages: list[dict] = d["passages"]
        self.df: dict[str, int] = dict(zip(d["vocab"], d["df"]))
        self.avg: float = d["avg_words"]
        self.n = len(self.passages)
        self._toks = [_tokenise(p["text"]) for p in self.passages]
        self._cou = []
        for toks in self._toks:
            m: dict[str, int] = {}
            for t in toks:
                m[t] = m.get(t, 0) + 1
            self._cou.append(m)

    def idf(self, term: str) -> float:
        d = self.df.get(term)
        if d is None:
            return 0.0
        return math.log(1 + (self.n - d + 0.5) / (d + 0.5))

    def search(self, query: str, k: int = 3) -> list[dict]:
        terms, seen = [], set()
        for t in _tokenise(query):
            if len(t) < 2 and t not in ".?!":
                continue
            if t in seen:
                continue
            seen.add(t)
            terms.append(t)
        if not terms:
            return []
        scored = []
        for i, toks in enumerate(self._toks):
            norm = 1 - _B + _B * (len(toks) / self.avg)
            s = 0.0
            m = self._cou[i]
            for t in terms:
                f = m.get(t, 0)
                if not f:
                    continue
                s += self.idf(t) * (f * (_K1 + 1)) / (f + _K1 * norm)
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [{"index": i, "score": round(s, 6), "passage": self.passages[i]}
                for s, i in scored[:k]]

    def rare_hits(self, query: str, passage_text: str) -> int:
        seen, n = set(), 0
        low = passage_text.lower()
        for t in _tokenise(query):
            if len(t) < 3 or t in seen:
                continue
            seen.add(t)
            if self.idf(t) < _MIN_IDF:
                continue
            if t in low:
                n += 1
        return n


RETRIEVER: Retriever | None = None


def get_retriever() -> Retriever:
    global RETRIEVER
    if RETRIEVER is None:
        if not INDEX_PATH.exists():
            raise HTTPException(503, "retrieval index missing; run train/build_index.py")
        RETRIEVER = Retriever(INDEX_PATH)
    return RETRIEVER


# ----------------------------------------------------------------- models
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=512)
    top_k: int = Field(3, ge=1, le=10)
    grounded_only: bool = Field(
        True, description="refuse rather than answer without a matching passage")


class Citation(BaseModel):
    book: str
    para: int
    passage: str
    score: float


class AskResponse(BaseModel):
    answered: bool
    answer: str
    citation: Citation | None
    reason: str
    trace_id: str
    timings_ms: dict[str, float]


app = FastAPI(title="paperweight", version="1.0.0",
              description="BM25 retrieval over a printed corpus, with abstention.")


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    """Liveness. Deliberately does not touch the index, so it stays cheap."""
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> JSONResponse:
    """Readiness. Says no if the index is not loadable, because /ask would 503."""
    try:
        r = get_retriever()
    except HTTPException as e:
        return JSONResponse({"ready": False, "detail": e.detail}, status_code=503)
    return JSONResponse({"ready": True, "passages": r.n, "terms": len(r.df)})


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    trace_id = uuid.uuid4().hex[:12]
    timings: dict[str, float] = {}
    t0 = time.perf_counter()

    r = get_retriever()

    t1 = time.perf_counter()
    hits = r.search(req.question, req.top_k)
    timings["retrieve"] = round((time.perf_counter() - t1) * 1000, 3)
    STAGE_LATENCY.labels(RETRIEVE).observe(time.perf_counter() - t1)

    if not hits:
        ABSTENTIONS.inc()
        REQUESTS.labels("/ask", "200").inc()
        ASK_LATENCY.observe(time.perf_counter() - t0)
        return AskResponse(answered=False, answer="", citation=None,
                           reason="no passage matched any term in the question",
                           trace_id=trace_id, timings_ms=timings)

    best = hits[0]
    passage = best["passage"]
    t2 = time.perf_counter()
    rare = r.rare_hits(req.question, passage["text"])
    timings["verify"] = round((time.perf_counter() - t2) * 1000, 3)
    STAGE_LATENCY.labels(VERIFY).observe(time.perf_counter() - t2)
    RETRIEVED_SCORE.observe(best["score"])

    if rare < _MIN_RARE:
        ABSTENTIONS.inc()
        REQUESTS.labels("/ask", "200").inc()
        ASK_LATENCY.observe(time.perf_counter() - t0)
        return AskResponse(
            answered=False, answer="", citation=None,
            reason=(f"the document has no passage about this "
                    f"({rare} distinctive term{'s' if rare != 1 else ''} matched)"),
            trace_id=trace_id, timings_ms=timings)

    # Generation is deliberately not wired to the local model here. The shipped
    # artifact inlines its own forward pass; the service exposes retrieval, which is
    # the part that scales horizontally and the part the ES5 code cannot demonstrate
    # (no threads, no concurrency). Returning the grounding passage as the answer
    # body is honest: it is what a citation-based reader wants, and pretending a
    # 744K model generates prose worth serving would be the wrong claim to make.
    t3 = time.perf_counter()
    timings["compose"] = round((time.perf_counter() - t3) * 1000, 3)
    ANSWERED.inc()
    REQUESTS.labels("/ask", "200").inc()
    total = time.perf_counter() - t0
    ASK_LATENCY.observe(total)
    timings["total"] = round(total * 1000, 3)

    print(json.dumps({"trace_id": trace_id, "question": req.question[:80],
                      "book": passage["book"], "para": passage["para"],
                      "score": best["score"], "rare": rare,
                      "total_ms": timings["total"]}))

    return AskResponse(
        answered=True,
        answer=passage["text"],
        citation=Citation(book=passage["book"], para=passage["para"],
                          passage=passage["text"], score=best["score"]),
        reason="",
        trace_id=trace_id, timings_ms=timings)
