"""Validation experiment: closed-world validation of extracted facts with SHACL, plus provenance and conflict handling.

OWL (the ontology experiment) answers "what else follows?"  -> open world: it INFERS, never rejects.
SHACL (here)   answers "is this data valid?" -> closed world: it REJECTS what doesn't fit.
We generate the SHACL rules ("shapes") from the OWL ontology, so there is still one source of truth.
"""
from __future__ import annotations

import json
from collections import defaultdict

import pyshacl
from pydantic import BaseModel, Field
from rdflib import OWL, RDF, BNode, Graph, Literal, Namespace
from rdflib.collection import Collection
from rdflib.namespace import XSD

from myontograph import llm
from myontograph.extraction import EX, SC, _typed_literal
from myontograph.ontology import PROJECT_ROOT, MyOntology, local_name

SH = Namespace("http://www.w3.org/ns/shacl#")
SHAPE = Namespace("http://example.org/shapes#")
VALIDATED_DIR = PROJECT_ROOT / "data" / "validated"

# The documents we extract from, with what we know about them (used for provenance and conflict resolution).
DOCUMENTS = {
    "story": {"file": "supply_chain_story.md", "date": None, "kind": "company overview, undated"},
    "email": {"file": "email_voltcells_update.md", "date": "2026-03-20", "kind": "email from the supplier VoltCells"},
}


# --------------------------------------------------------------------------------------
# 1. OWL ontology -> SHACL shapes
# --------------------------------------------------------------------------------------
def disjoint_groups(onto: MyOntology) -> list[list[str]]:
    groups = []
    for node in onto.graph.subjects(RDF.type, OWL.AllDisjointClasses):
        groups.append([local_name(m) for m in Collection(onto.graph, onto.graph.value(node, OWL.members))])
    return groups


def shapes_from_ontology(onto: MyOntology) -> Graph:
    """One small shape per rule, each with a human-readable message.

    domain          -> the subject of p must be an instance of the domain class   (sh:class on the node)
    range (object)  -> the value of p must be an instance of the range class       (sh:class on the path)
    range (data)    -> the value of p must have the range datatype                 (sh:datatype)
    Functional      -> at most one value                                           (sh:maxCount 1)
    AllDisjoint     -> an instance of A must not also be an instance of B          (sh:not / sh:or)
    """
    g = Graph()
    g.bind("sh", SH)
    g.bind("sc", SC)
    g.bind("shape", SHAPE)

    def node_shape(name: str, target_pred, target) -> Namespace:
        s = SHAPE[name]
        g.add((s, RDF.type, SH.NodeShape))
        g.add((s, target_pred, target))
        return s

    def property_rule(name: str, prop_iri, constraint, value, message: str) -> None:
        s = node_shape(name, SH.targetSubjectsOf, prop_iri)
        ps = SHAPE[name + "-path"]
        g.add((s, SH.property, ps))
        g.add((ps, SH.path, prop_iri))
        g.add((ps, constraint, value))
        g.add((ps, SH.message, Literal(message)))

    for p in sorted(onto.properties.values(), key=lambda p: p.name):
        if p.inverse_of or p.chain:
            continue  # derived relations never appear in extracted data
        if p.domain:
            s = node_shape(f"{p.name}-domain", SH.targetSubjectsOf, p.iri)
            g.add((s, SH["class"], SC[p.domain]))
            g.add((s, SH.message, Literal(f"only {a(p.domain)} may have '{p.name}'")))
        if p.range and p.kind == "object":
            property_rule(f"{p.name}-range", p.iri, SH["class"], SC[p.range], f"'{p.name}' must point to {a(p.range)}")
        if p.range and p.kind == "datatype":
            property_rule(f"{p.name}-datatype", p.iri, SH.datatype, XSD[p.range], f"'{p.name}' must be {a(p.range)}")
        if "Functional" in p.characteristics:
            property_rule(f"{p.name}-max1", p.iri, SH.maxCount, Literal(1), f"'{p.name}' may have only one value")

    for group in disjoint_groups(onto):
        for cls in group:
            others = [b for b in group if b != cls]
            s = node_shape(f"{cls}-disjoint", SH.targetClass, SC[cls])
            alternatives = []
            for b in others:
                alt = BNode()
                g.add((alt, SH["class"], SC[b]))
                alternatives.append(alt)
            head, not_node = BNode(), BNode()
            Collection(g, head, alternatives)
            g.add((not_node, SH["or"], head))
            g.add((s, SH["not"], not_node))
            g.add((s, SH.message, Literal(f"{a(cls)} cannot also be {' / '.join(a(o) for o in others)}")))
    return g


# --------------------------------------------------------------------------------------
# 2. Run the validation
# --------------------------------------------------------------------------------------
def a(word: str) -> str:
    """'a Supplier' / 'an Organization'."""
    return ("an " if word[0].lower() in "aeiou" else "a ") + word


KIND = {
    "ClassConstraintComponent": "wrong type",
    "DatatypeConstraintComponent": "wrong datatype",
    "MaxCountConstraintComponent": "too many values",
    "NotConstraintComponent": "disjoint classes",
}


def validate(data: Graph, onto: MyOntology, shapes: Graph, inference: str = "none") -> tuple[bool, list[dict]]:
    """Validate `data` against `shapes`. The ontology is mixed in so that the class hierarchy is known
    (a Manufacturer counts as an Organization). inference="none" = pure closed world;
    inference="rdfs" first lets RDFS rules ADD facts (see the notebook for why that's a trap)."""
    conforms, results, _ = pyshacl.validate(
        data, shacl_graph=shapes, ont_graph=onto.graph, inference=inference, allow_warnings=True)
    violations = []
    for r in results.subjects(RDF.type, SH.ValidationResult):
        comp = local_name(results.value(r, SH.sourceConstraintComponent))
        path, value = results.value(r, SH.resultPath), results.value(r, SH.value)
        violations.append({
            "entity": local_name(results.value(r, SH.focusNode)),
            "property": local_name(path) if path else None,
            "value": (local_name(value) if str(value).startswith(str(EX)) else str(value)) if value is not None else None,
            "kind": KIND.get(comp, comp),
            "message": str(results.value(r, SH.resultMessage)),
        })
    return conforms, sorted(violations, key=lambda v: (v["entity"], v["kind"], str(v["property"])))


def print_violations(violations: list[dict]) -> None:
    if not violations:
        print("  ✓ no violations")
    for v in violations:
        where = f"{v['entity']}" + (f".{v['property']}" if v["property"] else "")
        val = f" = {v['value']}" if v["value"] and v["value"] != v["entity"] and v["kind"] != "too many values" else ""
        print(f"  ✗ [{v['kind']:<16}] {where}{val}  →  {v['message']}")


# --------------------------------------------------------------------------------------
# 3. Provenance: which document said what (and the quote)
# --------------------------------------------------------------------------------------
def provenance_index(extractions: dict[str, BaseModel], onto: MyOntology) -> dict[tuple[str, str, str], list[dict]]:
    """(entity, property, value) -> [{document, evidence}] for every extracted fact."""
    index = defaultdict(list)
    for doc, result in extractions.items():
        for r in result.relations:
            index[(r.subject, r.predicate, r.object)].append({"document": doc, "evidence": r.evidence})
        for a in result.attributes:
            try:
                value = str(_typed_literal(a.value, onto.properties[a.property].range))
            except ValueError:
                value = a.value
            index[(a.subject, a.property, value)].append({"document": doc, "evidence": a.evidence})
    return dict(index)


def conflicts(data: Graph, violations: list[dict], prov: dict) -> list[dict]:
    """Turn 'too many values' violations into conflicts: every value, with where it came from."""
    out = []
    for v in violations:
        if v["kind"] != "too many values":
            continue
        values = sorted(str(o) for o in data.objects(EX[v["entity"]], SC[v["property"]]))
        out.append({
            "entity": v["entity"], "property": v["property"],
            "values": [{"value": val, "sources": prov.get((v["entity"], v["property"], val), [])} for val in values],
        })
    return out


# --------------------------------------------------------------------------------------
# 4. Claude proposes how to resolve each conflict; a human decides
# --------------------------------------------------------------------------------------
class Proposal(BaseModel):
    entity: str
    property: str
    keep_value: str | None = Field(description="The value to keep, or null if no single value should be kept")
    reasoning: str = Field(description="One or two sentences")
    needs_human: bool = Field(description="True if the evidence is not enough to decide safely")


class Proposals(BaseModel):
    proposals: list[Proposal]


RESOLVE_SYSTEM = """You help maintain a supply-chain knowledge graph. Several documents gave different values for a
property that may have only one value. For each conflict, propose which value to keep, using the evidence quotes and
what is known about each document (type, date). Prefer the most recent, most specific source. If the values are
both true at different times, or the evidence is insufficient, set keep_value to null and needs_human to true."""


def propose_resolutions(conflict_list: list[dict], run_id: str, force: bool = False) -> Proposals:
    cache = VALIDATED_DIR / f"proposals_{run_id}.json"
    if cache.exists() and not force:
        return Proposals.model_validate_json(cache.read_text(encoding="utf-8"))
    prompt = (f"<documents>\n{json.dumps(DOCUMENTS, indent=2)}\n</documents>\n\n"
              f"<conflicts>\n{json.dumps(conflict_list, indent=2, ensure_ascii=False)}\n</conflicts>\n\n"
              "Propose a resolution for each conflict.")
    result = llm.parse(prompt, Proposals, system=RESOLVE_SYSTEM, effort="medium")
    VALIDATED_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result


def apply_decisions(data: Graph, decisions: dict[tuple[str, str], str]) -> Graph:
    """For each (entity, property) -> value to keep, remove the other values. Returns a new graph."""
    g = Graph()
    for prefix, ns in data.namespaces():
        g.bind(prefix, ns)
    for t in data:
        g.add(t)
    for (entity, prop), keep in decisions.items():
        for o in list(g.objects(EX[entity], SC[prop])):
            if str(o) != keep:
                g.remove((EX[entity], SC[prop], o))
    return g
