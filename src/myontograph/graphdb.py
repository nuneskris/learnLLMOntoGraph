"""Neo4j experiment: map the validated RDF graph onto a Neo4j property graph, driven by the ontology.

Mapping rules (all derived from the OWL file, nothing hand-coded per class):
  class C                    -> labels  :Entity:C:<every ancestor of C>        (decision 2)
  object property p          -> relationship type UPPER_SNAKE(p)
  datatype property p        -> node property p (scalar if functional, list otherwise)
  property chain p = q1 o q2 -> derived relationship P stored with derived=true (decision l)
  provenance                 -> `sources` / `evidence` lists on relationships, and
                                `sources` + `evidence_<attr>` on nodes            (decision m)
SupplyAgreement stays a node (decision k). Only validated data is loaded (decision n).
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict

from neo4j import GraphDatabase
from rdflib import RDF, Graph, Literal, URIRef

from myontograph.extraction import EX, SC
from myontograph.ontology import MyOntology, PROJECT_ROOT, local_name

VALIDATED_DIR = PROJECT_ROOT / "data" / "validated"
_NAME_OK = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")  # labels/types are spliced into Cypher text, so be strict


def rel_type(name: str) -> str:
    """hasComponent -> HAS_COMPONENT (Neo4j naming convention)."""
    return re.sub(r"([a-z])([A-Z])", r"\1_\2", name).upper()


def _safe(name: str) -> str:
    if not _NAME_OK.match(name):
        raise ValueError(f"unsafe label/type name: {name!r}")
    return name


# --------------------------------------------------------------------------------------
# 1. Connection
# --------------------------------------------------------------------------------------
CORPUS_URI_DEFAULT = "bolt://localhost:7688"   # second Neo4j for the GraphRAG experiment (docker-compose: neo4j-corpus)


def connect(uri: str | None = None):
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
    driver = GraphDatabase.driver(
        uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ.get("NEO4J_PASSWORD", "ontograph123")),
        notifications_min_severity="OFF")  # hide server deprecation notices in notebook output
    driver.verify_connectivity()
    return driver


def run(driver, cypher: str, **params) -> list[dict]:
    with driver.session() as s:
        return [r.data() for r in s.run(cypher, **params)]


# --------------------------------------------------------------------------------------
# 2. The mapping, generated from the ontology
# --------------------------------------------------------------------------------------
def mapping(onto: MyOntology) -> dict:
    return {
        "labels": {c: ["Entity", c, *onto.ancestors(c)] for c in sorted(onto.classes)},
        "relationships": {p.name: rel_type(p.name) for p in onto.object_properties if not p.inverse_of},
        "derived": {p.name: p.chain for p in onto.object_properties if p.chain},
        "skipped": {p.name: f"inverse of {p.inverse_of}" for p in onto.object_properties if p.inverse_of},
        "properties": {p.name: ("one display name + `aliases` list" if p.name == "name"
                                else "single value" if "Functional" in p.characteristics else "list")
                       for p in onto.datatype_properties},
    }


# --------------------------------------------------------------------------------------
# 3. RDF graph -> rows ready for Cypher
# --------------------------------------------------------------------------------------
def _py(o: Literal):
    return o.toPython()  # xsd:integer -> int, xsd:date -> datetime.date (Neo4j Date), xsd:string -> str


def to_rows(g: Graph, onto: MyOntology, provenance: list[dict]) -> tuple[list[dict], list[dict]]:
    """Returns (nodes, relationships) as plain dicts. Provenance is attached from provenance.json."""
    prov = {(r["entity"], r["property"], r["value"]): r["sources"] for r in provenance}
    nodes = {}
    for s, o in g.subject_objects(RDF.type):
        if str(s).startswith(str(EX)) and str(o).startswith(str(SC)):
            nodes[local_name(s)] = {"id": local_name(s), "class": local_name(o), "props": {}, "docs": set()}

    rels = []
    for s, p, o in g:
        sid, pname = local_name(s), local_name(p)
        if sid not in nodes or p == RDF.type:
            continue
        if isinstance(o, URIRef):                      # object property -> relationship
            src = prov.get((sid, pname, local_name(o)), [])
            rels.append({"from": sid, "to": local_name(o), "type": rel_type(pname),
                         "sources": sorted({x["document"] for x in src}),
                         "evidence": [x["evidence"] for x in src]})
            nodes[sid]["docs"].update(x["document"] for x in src)
        else:                                          # datatype property -> node property
            nodes[sid]["props"].setdefault(pname, []).append(_py(o))
            src = prov.get((sid, pname, str(o)), [])
            if src:
                nodes[sid]["props"].setdefault(f"evidence_{pname}", []).extend(x["evidence"] for x in src)
                nodes[sid]["docs"].update(x["document"] for x in src)

    for n in nodes.values():
        props = n["props"]
        for pname, values in list(props.items()):
            if pname == "name":                        # one display name + aliases (Step 2 of the notebook)
                props["name"] = max(values, key=len)
                if len(values) > 1:
                    props["aliases"] = sorted(values)
            elif pname in onto.properties and "Functional" in onto.properties[pname].characteristics:
                props[pname] = values[0]               # validated: exactly one value
        props["sources"] = sorted(n.pop("docs"))
    return list(nodes.values()), rels


def load_validated(onto: MyOntology) -> tuple[list[dict], list[dict]]:
    g = Graph().parse(VALIDATED_DIR / "graph.ttl")
    provenance = json.loads((VALIDATED_DIR / "provenance.json").read_text(encoding="utf-8"))
    return to_rows(g, onto, provenance)


# --------------------------------------------------------------------------------------
# 4. Writing to Neo4j
# --------------------------------------------------------------------------------------
def reset(driver) -> None:
    """Decision 2: the graph is rebuildable, so every load starts from an empty database."""
    run(driver, "MATCH (n) DETACH DELETE n")
    run(driver, "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE")


def node_cypher(labels: list[str]) -> str:
    return (f"UNWIND $rows AS row\n"
            f"MERGE (n:Entity {{id: row.id}})\n"
            f"SET n:{':'.join(_safe(l) for l in labels[1:])}, n += row.props")


def rel_cypher(rtype: str) -> str:
    return (f"UNWIND $rows AS row\n"
            f"MATCH (a:Entity {{id: row.from}}), (b:Entity {{id: row.to}})\n"
            f"MERGE (a)-[r:{_safe(rtype)}]->(b)\n"
            f"SET r.sources = row.sources, r.evidence = row.evidence")


def write_nodes(driver, nodes: list[dict], onto: MyOntology) -> dict[str, int]:
    labels = mapping(onto)["labels"]
    by_class = defaultdict(list)
    for n in nodes:
        by_class[n["class"]].append({"id": n["id"], "props": n["props"]})
    for cls, rows in by_class.items():
        run(driver, node_cypher(labels[cls]), rows=rows)
    return {c: len(r) for c, r in sorted(by_class.items())}


def write_relationships(driver, rels: list[dict]) -> dict[str, int]:
    by_type = defaultdict(list)
    for r in rels:
        by_type[r["type"]].append(r)
    for rtype, rows in by_type.items():
        run(driver, rel_cypher(rtype), rows=rows)
    return {t: len(r) for t, r in sorted(by_type.items())}


def derived_cypher(name: str, chain: list[str], with_sources: bool = False) -> str:
    """Property chain p = q1 o q2 o ... -> one Cypher statement that materializes p (decision l).
    with_sources=True also copies the sources and evidence of the relationships it is derived from
    (decision t, the GraphRAG experiment), so answers based on derived facts can cite documents."""
    if with_sources:
        rs = [f"r{i}" for i in range(1, len(chain) + 1)]
        ends = [f"n{i}" for i in range(1, len(chain))] + ["y"]
        path = "(x)" + "".join(f"-[{r}:{_safe(rel_type(q))}]->({e})" for r, q, e in zip(rs, chain, ends))
        via = "n1" if len(chain) > 1 else "x"
        flat = "reduce(acc = [], l IN {0} | acc + coalesce(l, []))"                     # list of lists -> list
        unique = "[i IN range(0, size({0}) - 1) WHERE NOT {0}[i] IN {0}[0..i] | {0}[i]]"  # drop repeats, keep order
        return (f"MATCH {path}\n"
                f"WITH x, y, collect(DISTINCT {via}.id) AS via,\n"
                f"     {flat.format(' + '.join(f'collect({r}.sources)' for r in rs))} AS s,\n"
                f"     {flat.format(' + '.join(f'collect({r}.evidence)' for r in rs))} AS e\n"
                f"MERGE (x)-[r:{_safe(rel_type(name))}]->(y)\n"
                f"SET r.derived = true, r.via = via, r.rule = '{' o '.join(chain)}',\n"
                f"    r.sources = {unique.format('s')},\n"
                f"    r.evidence = {unique.format('e')}\n"
                f"RETURN count(r) AS created")
    hops = "".join(f"-[:{_safe(rel_type(q))}]->(n{i})" for i, q in enumerate(chain[:-1], 1))
    last = f"-[:{_safe(rel_type(chain[-1]))}]->(y)"
    via = "n1" if len(chain) > 1 else "x"
    return (f"MATCH (x){hops}{last}\n"
            f"WITH x, y, collect(DISTINCT {via}.id) AS via\n"
            f"MERGE (x)-[r:{_safe(rel_type(name))}]->(y)\n"
            f"SET r.derived = true, r.via = via, r.rule = '{' o '.join(chain)}'\n"
            f"RETURN count(r) AS created")


def write_derived(driver, onto: MyOntology, with_sources: bool = False) -> dict[str, int]:
    out = {}
    for name, chain in mapping(onto)["derived"].items():
        out[rel_type(name)] = run(driver, derived_cypher(name, chain, with_sources))[0]["created"]
    return out
