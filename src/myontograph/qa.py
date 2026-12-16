"""Question-answering experiment: ask the graph questions in plain English (text-to-Cypher), safely, and evaluate it.

Pipeline:  question -> 🤖 Cypher (from an ontology-generated schema) -> 🔒 read-only check
           -> 🗄️ Neo4j (read-only transaction) -> [on error: 🤖 one retry] -> 🤖 answer with sources
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Literal

from pydantic import BaseModel, Field

from myontograph import llm
from myontograph.graphdb import mapping, rel_type, run
from myontograph.ontology import PROJECT_ROOT, MyOntology

QA_DIR = PROJECT_ROOT / "data" / "qa"


# --- logging (log=True): print every step, including exactly what is sent to and received from Claude
def _log(title: str, body: str = "", max_lines: int | None = None) -> None:
    print(f"\n{'═' * 4} {title}")
    lines = body.splitlines()
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} more lines)"]
    for line in lines:
        print("   " + line)


def _stage(title: str, in_out: str) -> None:
    print(f"\n{'━' * 100}\n{title}\n   {in_out}\n{'━' * 100}")


def _short_schema(prompt: str, keep: int = 6) -> str:
    """The schema is ~55 lines and identical in every call: show its first lines only (Step 2 prints it in full)."""
    head, sep, rest = prompt.partition("<schema>\n")
    if not sep:
        return prompt
    body, _, tail = rest.partition("\n</schema>")
    lines = body.splitlines()
    shown = lines[:keep] + [f"... ({len(lines) - keep} more schema lines, printed in full in Step 2)"] if len(lines) > keep else lines
    return head + sep + "\n".join(shown) + "\n</schema>" + tail


def _cached_parse(prompt: str, schema: type[BaseModel], system: str, effort: str, tag: str,
                  log: bool = False) -> BaseModel:
    """Claude call cached on disk by content: same prompt -> same saved answer (no cost on re-runs)."""
    key = hashlib.sha1(f"{schema.__name__}|{effort}|{system}|{prompt}".encode()).hexdigest()[:16]
    path = QA_DIR / f"{tag}_{key}.json"
    cached = path.exists()
    if log:
        print(f"   (call: model={llm.MODEL}, effort={effort}, reply must fit the form {schema.__name__})")
        _log("IN  system prompt (the rules):", system)
        _log("IN  user message (the data, fenced in tags):", _short_schema(prompt))
    if cached:
        result = schema.model_validate_json(path.read_text(encoding="utf-8"))
    else:
        result = llm.parse(prompt, schema, system=system, effort=effort)
        QA_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    if log:
        where = f"saved answer reused: data/qa/{path.name}" if cached else f"answered by Claude now, saved to data/qa/{path.name}"
        _log(f"OUT Claude's reply ({where}):", result.model_dump_json(indent=2))
    return result


# --------------------------------------------------------------------------------------
# 1. What Claude knows about the graph: generated from the ontology (+ a few live values)
# --------------------------------------------------------------------------------------
def schema_for_llm(onto: MyOntology, driver, derived_sources: bool = False,
                   documents: dict[str, str] | None = None) -> str:
    """derived_sources: derived relationships also carry sources/evidence (GraphRAG experiment, decision t).
    documents: {document id: short description} for the 'sources' values (default: the two original documents)."""
    m = mapping(onto)
    lines = ["NODE LABELS (every node also carries :Entity and the labels of all its parent classes):"]
    for cls, labels in m["labels"].items():
        parents = labels[2:]
        also = f" (also {', '.join(':' + p for p in parents)})" if parents else ""
        lines.append(f"- :{cls}{also}: {onto.classes[cls].comment}")

    lines.append("\nRELATIONSHIPS (direction matters):")
    for p in sorted(onto.object_properties, key=lambda p: p.name):
        if p.inverse_of:
            inv = onto.properties[p.inverse_of]
            lines.append(f"- '{p.name}' is NOT stored: traverse (:{inv.range})<-[:{rel_type(inv.name)}]-(:{inv.domain}) instead.")
            continue
        notes = []
        if p.chain:
            notes.append(f"DERIVED from {' then '.join(rel_type(c) for c in p.chain)}; has properties derived=true, "
                         f"via (list of SupplyAgreement ids), rule"
                         + (", and sources/evidence copied from the relationships it is derived from" if derived_sources else ""))
        if "Transitive" in p.characteristics:
            notes.append(f"transitive: use [:{rel_type(p.name)}*1..] to include indirect ones")
        if "Functional" in p.characteristics:
            notes.append("at most one per start node")
        note = f" [{'; '.join(notes)}]" if notes else ""
        lines.append(f"- (:{p.domain})-[:{rel_type(p.name)}]->(:{p.range}){note} {p.comment}".rstrip())

    lines.append("\nNODE PROPERTIES:")
    lines.append("- every node: id (technical id, don't show it), name (string), aliases (list of strings; only when "
                 "the entity has several names), sources (list of document ids that mention it)")
    for p in sorted(onto.datatype_properties, key=lambda p: p.name):
        if p.name == "name":
            continue
        kind = "single value" if "Functional" in p.characteristics else "list"
        lines.append(f"- :{p.domain}.{p.name} ({p.range}, {kind}): {p.comment}".rstrip(": "))
    lines.append("- evidence_<property> (list of strings): quotes from the documents supporting that property")
    lines.append("- every stored relationship: sources (list of document ids), evidence (list of quotes)")

    lines.append("\nVALUES IN THE DATABASE (use them to match names; names may differ slightly from the question):")
    names_by_class = {}
    for r in run(driver, "MATCH (n:Entity) RETURN labels(n) AS labels, n.name AS name"):
        classes = [l for l in r["labels"] if l in onto.classes]
        most_specific = max(classes, key=lambda c: len(onto.ancestors(c)))   # Plant, not Facility
        names_by_class.setdefault(most_specific, []).append(r["name"])
    for cls in sorted(names_by_class):
        lines.append(f"- {cls} names: {', '.join(sorted(names_by_class[cls]))}")
    statuses = run(driver, "MATCH (s:Shipment) WHERE s.status IS NOT NULL RETURN collect(DISTINCT s.status) AS v")[0]["v"]
    lines.append(f"- Shipment.status values in use: {', '.join(sorted(statuses))} (null = unknown)")
    if documents:
        lines.append("- Document ids in sources: " + "; ".join(f"{d} ({about})" for d, about in documents.items()))
    else:
        lines.append("- Document ids in sources: story (company overview, undated), email (supplier email, 2026-03-20)")
    return "\n".join(lines)


def introspected_schema(driver) -> str:
    """The alternative (decision o, option 2): structure read from Neo4j itself, as most text-to-Cypher tools do.
    Labels, property names/types and relationship patterns, but no meanings, rules or example values."""
    lines = ["NODE LABELS AND PROPERTIES:"]
    props = {}
    for r in run(driver, "CALL db.schema.nodeTypeProperties() YIELD nodeLabels, propertyName, propertyTypes "
                         "RETURN nodeLabels, propertyName, propertyTypes"):
        key = ":" + ":".join(sorted(l for l in r["nodeLabels"]))
        if r["propertyName"]:
            props.setdefault(key, []).append(f"{r['propertyName']} ({'/'.join(r['propertyTypes'])})")
    for key in sorted(props):
        lines.append(f"- {key}: {', '.join(sorted(props[key]))}")
    lines.append("\nRELATIONSHIP PATTERNS:")
    patterns = {f"- (:{':'.join(sorted(r['la']))})-[:{r['t']}]->(:{':'.join(sorted(r['lb']))})"
                for r in run(driver, "MATCH (a)-[r]->(b) RETURN DISTINCT type(r) AS t, "
                                     "[l IN labels(a) WHERE l <> 'Entity'] AS la, [l IN labels(b) WHERE l <> 'Entity'] AS lb")}
    lines.extend(sorted(patterns))   # sorted: same text every run, so the cache works and results are reproducible
    lines.append("\nRELATIONSHIP PROPERTIES:")
    rprops = {}
    for r in run(driver, "CALL db.schema.relTypeProperties() YIELD relType, propertyName, propertyTypes "
                         "RETURN relType, propertyName, propertyTypes"):
        if r["propertyName"]:
            rprops.setdefault(r["relType"], []).append(f"{r['propertyName']} ({'/'.join(r['propertyTypes'])})")
    for key in sorted(rprops):
        lines.append(f"- {key}: {', '.join(sorted(rprops[key]))}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# 2. Claude writes Cypher
# --------------------------------------------------------------------------------------
class CypherQuery(BaseModel):
    cypher: str = Field(description="One read-only Cypher query")
    explanation: str = Field(description="One or two sentences: how the query answers the question")


CYPHER_SYSTEM = """You translate questions about a supply-chain knowledge graph into ONE read-only Cypher query for Neo4j 5.
Rules:
- Use only the labels, relationship types and properties in the schema. Respect relationship directions.
- Read-only: never use CREATE, MERGE, SET, DELETE, REMOVE, DROP, LOAD CSV, or procedures that write.
- Match entities by name case-insensitively and allow partial matches (toLower(...) CONTAINS ...), checking aliases too.
- Return readable values (names, numbers, dates), not internal ids or whole nodes.
- When the answer depends on documents, also return the `sources` of the key node or relationship in a column named sources.
- Questions about 'now', 'current' or 'today' use the parameter $asOf (a 'YYYY-MM-DD' string; wrap it as date($asOf))."""


def cypher_prompt(question: str, schema: str) -> str:
    return f"<schema>\n{schema}\n</schema>\n\n<question>\n{question}\n</question>"


def write_cypher(question: str, schema: str, log: bool = False) -> CypherQuery:
    return _cached_parse(cypher_prompt(question, schema), CypherQuery, CYPHER_SYSTEM, "medium", "cypher", log)


def fix_cypher(question: str, schema: str, failed: str, error: str, log: bool = False) -> CypherQuery:
    prompt = (cypher_prompt(question, schema) +
              f"\n\nYour previous query failed.\n<previous_query>\n{failed}\n</previous_query>\n"
              f"<error>\n{error}\n</error>\nWrite a corrected query.")
    return _cached_parse(prompt, CypherQuery, CYPHER_SYSTEM, "medium", "fix", log)


# --------------------------------------------------------------------------------------
# 3. Safety: two independent locks
# --------------------------------------------------------------------------------------
_WRITE = re.compile(r"\b(CREATE|MERGE|SET|DELETE|DETACH|REMOVE|DROP|FOREACH|LOAD\s+CSV)\b"
                    r"|\bCALL\s+(dbms|db\.create|apoc\.(create|merge|refactor|periodic))", re.IGNORECASE)


def looks_read_only(cypher: str) -> bool:
    """Lock 1: refuse queries containing write keywords (cheap, but text checks can be fooled)."""
    return _WRITE.search(cypher) is None


def run_read_only(driver, cypher: str, **params) -> list[dict]:
    """Lock 2: run inside a READ transaction. Neo4j itself refuses any write, whatever the text says."""
    with driver.session(default_access_mode="READ") as session:
        return session.execute_read(lambda tx: [r.data() for r in tx.run(cypher, **params)])


def jsonable(rows: list[dict]) -> list[dict]:
    return json.loads(json.dumps(rows, default=str))


# --------------------------------------------------------------------------------------
# 4. Claude answers from the rows
# --------------------------------------------------------------------------------------
class Answer(BaseModel):
    answer: str = Field(description="Short plain-English answer")
    sources: list[str] = Field(description="Document ids the answer relies on (from the results); empty if none")


ANSWER_SYSTEM = """You answer questions about a supply-chain knowledge graph using ONLY the query results provided.
Do not add outside knowledge. If the results are empty, say the graph contains no answer.
Mention which documents the facts come from when the results include sources. Be concise (1-4 sentences or a short list)."""


def write_answer(question: str, cypher: str, rows: list[dict], log: bool = False) -> Answer:
    prompt = (f"<question>{question}</question>\n<query>\n{cypher}\n</query>\n"
              f"<results>\n{json.dumps(rows, ensure_ascii=False, indent=1)}\n</results>")
    return _cached_parse(prompt, Answer, ANSWER_SYSTEM, "low", "answer", log)


# --------------------------------------------------------------------------------------
# 5. The whole pipeline
# --------------------------------------------------------------------------------------
def ask(question: str, onto: MyOntology, driver, schema: str, as_of: str, log: bool = False) -> dict:
    """The pipeline. log=True prints every step: the prompts sent to Claude, its replies, the locks, the rows."""
    trace = {"question": question, "attempts": []}
    if log:
        _stage("① 🤖 CLAUDE WRITES ONE CYPHER QUERY", "IN schema + question  →  OUT one Cypher query")
    query = write_cypher(question, schema, log)
    for attempt in range(2):                                   # first try + one retry (decision s)
        step = {"cypher": query.cypher, "explanation": query.explanation}
        trace["attempts"].append(step)
        ok = looks_read_only(query.cypher)
        if log:
            _stage("② 🔒 LOCK 1: KEYWORD CHECK", "IN the query  →  OUT pass / refuse")
            _log("IN  the query (no CREATE, MERGE, SET, DELETE, ... allowed):", query.cypher)
            _log(f"OUT {'passed' if ok else 'REFUSED: the query is not run'}")
        if not ok:
            step["error"] = "refused: query contains a write keyword"
            break
        try:
            if log:
                _stage("③ 🗄️ NEO4J RUNS THE QUERY (LOCK 2: inside a READ transaction)", "IN query + parameters  →  OUT rows")
                _log("IN  the same query, with parameters:", json.dumps({"asOf": as_of}))
            rows = jsonable(run_read_only(driver, query.cypher, asOf=as_of))
            if log:
                _log(f"OUT {len(rows)} row(s):", "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) or "(none)")
                _stage("④ 🤖 CLAUDE WRITES THE ANSWER FROM THE ROWS ONLY", "IN question + query + rows  →  OUT answer + sources")
            trace.update(rows=rows, answer=write_answer(question, query.cypher, rows, log).model_dump())
            return trace
        except Exception as e:                                 # syntax or runtime error from Neo4j
            step["error"] = f"{type(e).__name__}: {e}"[:600]
            if log:
                _log("Neo4j refused the query:", step["error"])
            if attempt == 0:
                if log:
                    _stage("①b 🤖 ONE RETRY", "IN schema + question + failed query + error  →  OUT a corrected query")
                query = fix_cypher(question, schema, query.cypher, step["error"], log)
    trace.update(rows=None, answer={"answer": "Could not answer: the query failed.", "sources": []})
    return trace


# --------------------------------------------------------------------------------------
# 6. Evaluation against hand-written reference queries
# --------------------------------------------------------------------------------------
# One reference query per competency question (data/domain/competency_questions.md), written by hand.
# Judgement calls are noted: they are part of what "correct" means.
REFERENCE = {
    "CQ1": """MATCH (prod:Product {name: 'E-Bike X1'})-[:HAS_COMPONENT*1..]->(part:Part)<-[:SUPPLIES]-(s:Supplier)
RETURN s.name AS supplier, collect(DISTINCT part.name) AS parts ORDER BY supplier""",
    "CQ2": """// 'at risk' = contains, directly or indirectly, a part VoltCells supplies
MATCH (s:Supplier)-[:SUPPLIES]->(:Part)<-[:HAS_COMPONENT*1..]-(prod:Product)
WHERE toLower(s.name) CONTAINS 'voltcells'
RETURN DISTINCT prod.name AS product ORDER BY product""",
    "CQ3": """// lead times in force on $asOf
MATCH (prod:Product {name: 'E-Bike X1'})-[:HAS_COMPONENT*1..]->(part:Part)
      <-[:COVERS_PART]-(a:SupplyAgreement)<-[:HAS_AGREEMENT]-(s:Supplier)
WHERE a.validFrom IS NULL OR a.validFrom <= date($asOf)
WITH part, s, a ORDER BY coalesce(a.validFrom, date('1900-01-01')) DESC
WITH part, s, collect(a)[0] AS current
RETURN part.name AS part, s.name AS supplier, current.leadTimeDays AS leadTimeDays ORDER BY leadTimeDays DESC""",
    "CQ4": """MATCH (part:Part)<-[:SUPPLIES]-(s:Supplier)
WITH part, collect(s.name) AS suppliers WHERE size(suppliers) = 1
RETURN part.name AS part, suppliers[0] AS onlySupplier ORDER BY part""",
    "CQ5": """// 'warehouses' = facilities of class Warehouse (the Lyon plant also stores cells, but is a Plant)
MATCH (w:Warehouse)-[:STORES]->(p:Part) WHERE p.name CONTAINS '21700'
MATCH (w)-[:LOCATED_IN]->(c:City)
RETURN w.name AS warehouse, c.name AS city ORDER BY warehouse""",
    "CQ6": """// 'in transit' = not yet delivered (a delayed shipment is still on its way)
MATCH (sh:Shipment)-[:SHIPS_TO]->(:Plant)-[:LOCATED_IN]->(:City {name: 'Lyon'})
WHERE sh.status IS NULL OR sh.status <> 'delivered'
MATCH (sh)-[:CARRIES]->(i:Item)
RETURN sh.name AS shipment, sh.status AS status, i.name AS carries, sh.quantity AS quantity""",
    "CQ7": """MATCH (o:Organization)-[:OPERATES]->(f:Facility)-[:LOCATED_IN]->(:City)-[:IN_COUNTRY]->(c:Country)
WHERE toLower(o.name) CONTAINS 'acme'
RETURN f.name AS facility, c.name AS country ORDER BY facility""",
    "CQ8": """MATCH (sh:Shipment)-[:SHIPS_FROM]->(f:Facility)-[:LOCATED_IN]->(:City)-[:IN_COUNTRY]->(:Country {name: 'Poland'})
WHERE date('2026-03-01') <= sh.shipDate < date('2026-04-01')
RETURN sh.name AS shipment, f.name AS from, sh.shipDate AS shipped""",
}

def _values(rows) -> set[str]:
    out = set()

    def add(v):
        if isinstance(v, list):
            for x in v:
                add(x)
        elif isinstance(v, dict):
            for x in v.values():
                add(x)
        elif v is not None:
            out.add(str(v).strip().lower())

    for r in rows or []:
        add(r)
    return out


def value_recall(reference_rows, generated_rows, ignore: set[str] = frozenset()) -> float:
    """Share of the reference result's values that also appear in the generated result (objective check)."""
    ref = _values(reference_rows) - {s.lower() for s in ignore}
    if not ref:
        return 1.0 if not generated_rows else 0.0
    return len(ref & _values(generated_rows)) / len(ref)


class Judgement(BaseModel):
    verdict: Literal["correct", "partially_correct", "incorrect"]
    reason: str = Field(description="One sentence")


JUDGE_SYSTEM = """You grade answers from a question-answering system over a knowledge graph.
You get the question, the REFERENCE result (ground truth, from a hand-written query) and the system's ANSWER.
correct = same facts as the reference (wording and extra helpful context are fine);
partially_correct = some reference facts missing or one wrong detail; incorrect = wrong or no answer."""


def judge(question: str, reference_rows: list[dict], answer: str, log: bool = False) -> Judgement:
    prompt = (f"<question>{question}</question>\n"
              f"<reference_result>\n{json.dumps(reference_rows, ensure_ascii=False, indent=1)}\n</reference_result>\n"
              f"<answer>{answer}</answer>")
    return _cached_parse(prompt, Judgement, JUDGE_SYSTEM, "low", "judge", log)


def score(question: str, reference_rows: list[dict], trace: dict, log: bool = False) -> dict:
    """Score one pipeline run two ways: value recall (objective, Python) and a verdict (semantic, Claude as judge)."""
    recall = value_recall(reference_rows, trace["rows"])
    if log:
        ref, got = _values(reference_rows), _values(trace["rows"])
        _stage("⑤ 🐍 VALUE RECALL (objective)", "IN reference rows + pipeline rows  →  OUT share of reference values found")
        _log("IN  values in the reference rows (the answer key):", ", ".join(sorted(ref)))
        _log("IN  values in the rows the pipeline got:", ", ".join(sorted(got)) or "(none)")
        _log(f"OUT recall = {len(ref & got)}/{len(ref)} = {recall:.2f}",
             "missing: " + (", ".join(sorted(ref - got)) or "nothing"))
        _stage("⑥ 🤖 CLAUDE AS JUDGE (semantic)", "IN question + reference rows + the answer  →  OUT verdict + reason")
    verdict = judge(question, reference_rows, trace["answer"]["answer"], log)
    return {"recall": recall, "verdict": verdict.verdict, "reason": verdict.reason, "retried": len(trace["attempts"]) > 1}


def evaluate(questions: dict[str, str], reference_rows: dict[str, list], onto: MyOntology, driver,
             schema: str, as_of: str, workers: int = 4) -> list[dict]:
    """Run every question through the pipeline and score it two ways: value recall (objective) and a Claude judge."""
    from concurrent.futures import ThreadPoolExecutor

    def one(cq):
        trace = ask(questions[cq], onto, driver, schema, as_of)
        return {"cq": cq, "trace": trace, **score(questions[cq], reference_rows[cq], trace)}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, questions))
