"""GraphRAG experiment: answer questions from the knowledge graph (GraphRAG) or from the text (plain RAG), and compare.

Three ways to give Claude the knowledge it needs to answer a question:
  A. GraphRAG             question -> Cypher -> rows from the graph -> answer       (the question-answering experiment)
  B. Documents in prompt  question + ALL documents -> answer                        ("long context")
  C. Vector RAG           question -> most similar text chunks (embeddings) -> answer

To compare them fairly we need more than two documents, and an answer key that doesn't depend on any of the
three pipelines. So: a hand-written scenario (data/corpus/scenario.json) -> Claude writes one document per event
-> the full pipeline (extract, validate, load) builds the graph -> every approach answers the same questions ->
graded against a hand-written answer key (data/corpus/answer_key.json).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Literal
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from rdflib import Graph

from myontograph import extraction, llm, validation
from myontograph.ontology import PROJECT_ROOT, MyOntology

CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
DOCS_DIR = CORPUS_DIR / "documents"
EXTRACTED_DIR = CORPUS_DIR / "extracted"
VALIDATED_DIR = CORPUS_DIR / "validated"
ANSWERS_DIR = CORPUS_DIR / "answers"
EMBED_DIR = PROJECT_ROOT / ".cache" / "fastembed"     # the embedding model (~65 MB, git-ignored)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"                 # small, free, runs locally


# --------------------------------------------------------------------------------------
# 0. Claude calls, cached on disk with their token usage (so re-runs are free and costs stay visible)
# --------------------------------------------------------------------------------------
def _cached(tag: str, prompt: str, system: str, effort: str, schema: type[BaseModel] | None = None):
    key = hashlib.sha1(f"{schema.__name__ if schema else 'text'}|{effort}|{system}|{prompt}".encode()).hexdigest()[:16]
    path = ANSWERS_DIR / f"{tag}_{key}.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
    else:
        out = (llm.parse(prompt, schema, system=system, effort=effort).model_dump() if schema
               else llm.ask(prompt, system=system, effort=effort))
        saved = {"result": out, "usage": llm.last_usage()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
    return (schema.model_validate(saved["result"]) if schema else saved["result"]), saved["usage"]


# --------------------------------------------------------------------------------------
# 1. The scenario (ground truth) and the documents Claude writes from it
# --------------------------------------------------------------------------------------
def load_scenario() -> dict:
    return json.loads((CORPUS_DIR / "scenario.json").read_text(encoding="utf-8"))


def load_answer_key() -> list[dict]:
    return json.loads((CORPUS_DIR / "answer_key.json").read_text(encoding="utf-8"))["questions"]


def _long_date(iso: str) -> str:
    import datetime as dt
    d = dt.date.fromisoformat(iso)
    return f"{d.day} {d.strftime('%B %Y')}"


def header(brief: dict) -> str:
    """The metadata line block every generated document starts with (written by us, not by Claude)."""
    return (f"Document: {brief['id']}\nDate: {_long_date(brief['date'])}\nType: {brief['kind']}\n"
            f"From: {brief['sender']}\nTo: {brief['recipient']}\n\n")


WRITER_SYSTEM = """You write realistic business documents for a FICTIONAL company, Acme Bikes (an e-bike maker), to build a test corpus.
Rules:
- Include every item in <facts> and <context>, each stated clearly at least once. Keep identifiers, numbers and dates exactly as given.
- Add no other concrete facts: no other companies, products, places, identifiers, quantities, dates or prices. You may add a subject line, a greeting, people's first names and natural business wording.
- Write the body only (no From/To/Date header: it is added separately). 90 to 200 words. Plain text."""


def writer_prompt(brief: dict) -> str:
    facts = "\n".join(f"- {f}" for f in brief["facts"]) or "(none)"
    context = "\n".join(f"- {c}" for c in brief["context"]) or "(none)"
    return (f"<document_type>{brief['kind']}, dated {_long_date(brief['date'])}, from {brief['sender']} "
            f"to {brief['recipient']}</document_type>\n<facts>\n{facts}\n</facts>\n<context>\n{context}\n</context>")


def generate_document(brief: dict) -> tuple[str, dict | None]:
    """Claude writes the document from its brief (cached in data/corpus/documents/<id>.md)."""
    path = DOCS_DIR / f"{brief['id']}.md"
    if path.exists():
        return path.read_text(encoding="utf-8"), None
    body, usage = _cached("write", writer_prompt(brief), WRITER_SYSTEM, "low")
    text = header(brief) + body.strip() + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text, usage


def _norm(s: str) -> str:
    s = re.sub(r"(?<=\d)[,   ](?=\d{3}\b)", "", s.lower())      # 20,000 / 20 000 -> 20000
    return s.replace("‑", "-").replace("–", "-")


def missing_facts(text: str, brief: dict) -> list[str]:
    """Fact check of a generated document: which of the brief's must-include strings are absent?"""
    return [m for m in brief.get("must_include", []) if _norm(m) not in _norm(text)]


def load_corpus(scenario: dict) -> dict[str, str]:
    """document id -> text, in time order (the undated overview first)."""
    out = {}
    for b in sorted(scenario["documents"], key=lambda b: b["date"] or ""):
        if b.get("file"):
            out[b["id"]] = (f"Document: {b['id']}\nDate: {_long_date(b['date']) if b['date'] else 'undated'}\n"
                            f"Type: {b['kind']}\n\n" + extraction.read_document(b["file"]))
        else:
            out[b["id"]] = (DOCS_DIR / f"{b['id']}.md").read_text(encoding="utf-8")
    return out


def document_dates(scenario: dict) -> dict[str, str | None]:
    return {b["id"]: b["date"] for b in scenario["documents"]}


# --------------------------------------------------------------------------------------
# 2. Extraction at scale: one document at a time, in time order, each seeing the entities found so far
# --------------------------------------------------------------------------------------
REUSED = {"story": "story_v03", "email": "email_v03"}   # already extracted with ontology v0.3 (validation experiment)


def extract_corpus(corpus: dict[str, str], onto: MyOntology) -> dict[str, BaseModel]:
    results, known = {}, {}
    for doc_id, text in corpus.items():
        if doc_id in REUSED:
            result = extraction.extract("", onto, REUSED[doc_id])                     # cached
        else:
            result = extraction.extract(text, onto, doc_id, known_entities=list(known.values()),
                                        cache_dir=EXTRACTED_DIR)
        results[doc_id] = result
        for e in extraction.entity_list(result):
            known.setdefault(e["id"], e)                                              # first name/type wins
    return results


# --------------------------------------------------------------------------------------
# 3. Validation at scale: conflicts resolved by a policy (newest document wins), other errors quarantined
# --------------------------------------------------------------------------------------
def resolve_by_recency(conflict_list: list[dict], dates: dict[str, str | None]) -> tuple[dict, list[str]]:
    """For each conflict keep the value stated by the most recent document (undated = oldest).
    Returns decisions {(entity, property): value} and one explanation line per decision."""
    decisions, notes = {}, []
    for c in conflict_list:
        def newest(v):
            return max((dates.get(s["document"]) or "0000" for s in v["sources"]), default="0000")
        ranked = sorted(c["values"], key=newest, reverse=True)
        keep = ranked[0]
        decisions[(c["entity"], c["property"])] = keep["value"]
        others = ", ".join(f"{v['value']!r} ({', '.join(s['document'] for s in v['sources']) or '?'})" for v in ranked[1:])
        notes.append(f"{c['entity']}.{c['property']}: keep {keep['value']!r} "
                     f"({', '.join(s['document'] for s in keep['sources'])}, newest)  over  {others}")
    return decisions, notes


def quarantine(g: Graph, violations: list[dict]) -> tuple[Graph, list[dict]]:
    """Remove the triples behind violations that a policy can't fix (wrong type, wrong datatype...).
    They are kept in a list for a human to review, not silently lost."""
    out = Graph()
    for prefix, ns in g.namespaces():
        out.bind(prefix, ns)
    bad = set()
    for v in violations:
        if v["kind"] == "too many values" or not v["property"]:
            continue
        for o in g.objects(extraction.EX[v["entity"]], extraction.SC[v["property"]]):
            if v["value"] is None or str(o).split("#")[-1] == v["value"] or str(o) == v["value"]:
                bad.add((extraction.EX[v["entity"]], extraction.SC[v["property"]], o))
    for t in g:
        if t not in bad:
            out.add(t)
    removed = [v for v in violations if v["kind"] != "too many values"]
    return out, removed


def save_validated(g: Graph, prov: dict) -> None:
    VALIDATED_DIR.mkdir(parents=True, exist_ok=True)
    g.serialize(VALIDATED_DIR / "graph.ttl", format="turtle")
    records = [{"entity": e, "property": p, "value": v, "sources": s} for (e, p, v), s in prov.items()]
    (VALIDATED_DIR / "provenance.json").write_text(json.dumps(records, indent=1, ensure_ascii=False), encoding="utf-8")


def load_validated(onto: MyOntology):
    from myontograph.graphdb import to_rows
    g = Graph().parse(VALIDATED_DIR / "graph.ttl")
    provenance = json.loads((VALIDATED_DIR / "provenance.json").read_text(encoding="utf-8"))
    return to_rows(g, onto, provenance)


def _fingerprint(items) -> str:
    return hashlib.sha1(json.dumps(sorted(json.dumps(i, sort_keys=True, default=str) for i in items)).encode()).hexdigest()


def load_if_changed(driver, onto: MyOntology, nodes: list[dict], rels: list[dict]) -> str:
    """Idempotent load: rebuild the graph only if its content differs from what Neo4j already holds.
    (A rebuild can change the order in which Neo4j returns rows, which changes prompts and so re-asks Claude.)"""
    from myontograph import graphdb as gdb
    want = _fingerprint([[n["id"], n["props"]] for n in nodes] +
                        [[r["from"], r["type"], r["to"], r["sources"], r["evidence"]] for r in rels])
    have = _fingerprint([[r["id"], {k: v for k, v in r["props"].items() if k != "id"}] for r in gdb.run(
        driver, "MATCH (n:Entity) RETURN n.id AS id, properties(n) AS props")] +
        [[r["a"], r["t"], r["b"], r["s"], r["e"]] for r in gdb.run(
            driver, "MATCH (a)-[r]->(b) WHERE r.derived IS NULL "
                    "RETURN a.id AS a, type(r) AS t, b.id AS b, r.sources AS s, r.evidence AS e")])
    if want == have:
        return "unchanged: the database already holds exactly this graph, so nothing was rewritten"
    gdb.reset(driver)
    gdb.write_nodes(driver, nodes, onto)
    gdb.write_relationships(driver, rels)
    gdb.write_derived(driver, onto, with_sources=True)
    return "loaded: the database was emptied and rebuilt from the validated graph"


# --------------------------------------------------------------------------------------
# 4. Approach B: all documents in the prompt
# --------------------------------------------------------------------------------------
class Answer(BaseModel):
    answer: str = Field(description="Short plain-English answer")
    sources: list[str] = Field(description="Ids of the documents the answer relies on; empty if none")


TEXT_SYSTEM = """You answer questions about a company's supply chain using ONLY the documents provided.
Today is {as_of}. Documents are dated; when facts changed over time, give what is true today and mention relevant changes.
Do not add outside knowledge. If the documents don't contain the answer, say so.
Cite the ids of the documents you used. Be concise (1-4 sentences or a short list)."""


def documents_prompt(question: str, docs: dict[str, str]) -> str:
    blocks = "\n".join(f"<document id=\"{d}\">\n{t.strip()}\n</document>" for d, t in docs.items())
    return f"<documents>\n{blocks}\n</documents>\n\n<question>\n{question}\n</question>"


def answer_from_documents(question: str, docs: dict[str, str], as_of: str, tag: str = "docs"):
    prompt = documents_prompt(question, docs)
    ans, usage = _cached(tag, prompt, TEXT_SYSTEM.format(as_of=as_of), "medium", Answer)
    return ans, usage, prompt


# --------------------------------------------------------------------------------------
# 5. Approach C: vector RAG (chunks + embeddings + similarity search)
# --------------------------------------------------------------------------------------
def chunk_corpus(corpus: dict[str, str], max_words: int = 90) -> list[dict]:
    """Split each document into chunks of whole paragraphs (about max_words). Every chunk keeps a short header
    (document id, date, sender), so a chunk read on its own still says where and when it comes from."""
    chunks = []
    for doc_id, text in corpus.items():
        head, _, body = text.partition("\n\n")
        meta = {k.strip(): v.strip() for k, _, v in (line.partition(":") for line in head.splitlines())}
        tag = f"[{doc_id} | {meta.get('Date', '')} | {meta.get('From', meta.get('Type', ''))}]"
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf = []
        for p in paras:
            if buf and len(" ".join(buf + [p]).split()) > max_words:
                chunks.append({"doc": doc_id, "text": f"{tag}\n" + "\n".join(buf)})
                buf = []
            buf.append(p)
        if buf:
            chunks.append({"doc": doc_id, "text": f"{tag}\n" + "\n".join(buf)})
    return chunks


class VectorIndex:
    """Embeds every chunk once (cached on disk), then finds the chunks most similar to a question."""

    def __init__(self, chunks: list[dict]):
        from fastembed import TextEmbedding
        self.chunks = chunks
        self.model = TextEmbedding(EMBED_MODEL, cache_dir=str(EMBED_DIR))
        key = hashlib.sha1(json.dumps([c["text"] for c in chunks]).encode()).hexdigest()[:16]
        path = CORPUS_DIR / "embeddings" / f"chunks_{key}.npy"
        if path.exists():
            self.vectors = np.load(path)
        else:
            self.vectors = self._embed([c["text"] for c in chunks])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.vectors)

    def _embed(self, texts: list[str]) -> np.ndarray:
        v = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)       # unit length: dot product = cosine similarity

    def search(self, question: str, k: int = 5) -> list[tuple[float, dict]]:
        q = self._embed([question])[0]
        scores = self.vectors @ q
        return [(float(scores[i]), self.chunks[i]) for i in np.argsort(-scores)[:k]]


def chunks_prompt(question: str, hits: list[tuple[float, dict]]) -> str:
    blocks = "\n".join(f"<excerpt document=\"{c['doc']}\">\n{c['text']}\n</excerpt>" for _, c in hits)
    return f"<excerpts>\n{blocks}\n</excerpts>\n\n<question>\n{question}\n</question>"


CHUNK_SYSTEM = TEXT_SYSTEM.replace("using ONLY the documents provided", "using ONLY the document excerpts provided "
                                   "(the most relevant passages found by a search, not whole documents)")


def answer_from_chunks(question: str, index: VectorIndex, as_of: str, k: int = 5):
    hits = index.search(question, k)
    prompt = chunks_prompt(question, hits)
    ans, usage = _cached("chunks", prompt, CHUNK_SYSTEM.format(as_of=as_of), "medium", Answer)
    return ans, usage, prompt, hits


# --------------------------------------------------------------------------------------
# 6. Grading: the same two scores for every approach
# --------------------------------------------------------------------------------------
def mention_recall(answer: str, must_mention: list[str]) -> tuple[float, list[str]]:
    """Objective score: share of the key's must-mention words found in the answer text."""
    missing = [m for m in must_mention if _norm(m) not in _norm(answer)]
    return 1 - len(missing) / len(must_mention), missing


class Judgement(BaseModel):
    verdict: Literal["correct", "partially_correct", "incorrect"]
    reason: str = Field(description="One sentence")


JUDGE_SYSTEM = """You grade answers about a company's supply chain against an ANSWER KEY written by a person who knows the truth.
correct = the answer states the key's facts (wording and extra correct context are fine);
partially_correct = some key facts missing, or one wrong detail;
incorrect = wrong, or no answer (e.g. "the documents/graph don't say") when the key has one.
Reply with verdict = correct, partially_correct or incorrect."""


def judge(question: str, key_answer: str, answer: str):
    prompt = (f"<question>{question}</question>\n<answer_key>{key_answer}</answer_key>\n<answer>{answer}</answer>")
    j, usage = _cached("judge", prompt, JUDGE_SYSTEM, "low", Judgement)
    return j, usage
