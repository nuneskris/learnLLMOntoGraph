"""Drafting experiment: let the LLM draft an ontology, then compare it with the hand-built one.

Key idea: the LLM never writes OWL syntax. It fills a *typed structure* (Pydantic) via structured
output, and our code turns that into Turtle. The schema constrains the LLM; the code guarantees valid OWL.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from rdflib import OWL, RDF, RDFS, XSD, Graph, Literal as RDFLiteral, Namespace

from myontograph import llm
from myontograph.ontology import PROJECT_ROOT, MyOntology

DOMAIN_DIR = PROJECT_ROOT / "data" / "domain"
DRAFT_DIR = PROJECT_ROOT / "data" / "drafts"
DRAFT_NS = Namespace("http://example.org/draft#")


# --------------------------------------------------------------------------------------
# 1. The shape we force the LLM to answer in
# --------------------------------------------------------------------------------------
class DraftClass(BaseModel):
    name: str = Field(description="UpperCamelCase class name, singular, e.g. 'Supplier'")
    parent: str | None = Field(description="Name of the single parent class defined in this draft, or null")
    description: str


class DraftObjectProperty(BaseModel):
    name: str = Field(description="lowerCamelCase verb phrase, e.g. 'supplies'")
    domain: str = Field(description="Class name the relationship starts from")
    range: str = Field(description="Class name the relationship points to")
    transitive: bool
    functional: bool = Field(description="True if each subject can have at most one value")
    description: str


class DraftDatatypeProperty(BaseModel):
    name: str = Field(description="lowerCamelCase attribute name, e.g. 'leadTimeDays'")
    domain: str = Field(description="Class name the attribute belongs to")
    datatype: Literal["string", "integer", "decimal", "date", "boolean"]
    description: str


class QuestionCoverage(BaseModel):
    question: str
    terms_used: list[str] = Field(description="Names of classes/properties from this draft needed to answer it")
    answerable: bool


class OntologyDraft(BaseModel):
    classes: list[DraftClass]
    object_properties: list[DraftObjectProperty]
    datatype_properties: list[DraftDatatypeProperty]
    question_coverage: list[QuestionCoverage] = Field(
        description="One entry per competency question; empty list if no questions were given")
    design_notes: str = Field(description="Short notes on key modeling choices and trade-offs")


SYSTEM = """You are an experienced ontology engineer. You design small, clean OWL ontologies.
Principles:
- Model only what the inputs need. Prefer fewer, well-chosen terms over many.
- Classes are types of things (UpperCamelCase, singular). Do not create classes for individual things
  (e.g. a specific company or product) - those are data, not schema.
- Each class has at most one parent, and the parent must be a class in your draft.
- Every property's domain and range must be classes in your draft.
- If a relationship needs its own attributes (e.g. a value that depends on two things), model it as a class."""


def load_inputs() -> tuple[str, list[str]]:
    story = (DOMAIN_DIR / "supply_chain_story.md").read_text(encoding="utf-8")
    cq_text = (DOMAIN_DIR / "competency_questions.md").read_text(encoding="utf-8")
    questions = [m.group(1).strip() for m in re.finditer(r"^\s*\d+\.\s+(.*)$", cq_text, re.M)]
    return story, questions


def build_prompt(variant: Literal["story", "questions", "both"]) -> str:
    """The exact user message Claude receives for a variant (the system prompt is SYSTEM)."""
    story, questions = load_inputs()
    parts = ["Design an OWL ontology for this domain."]
    if variant in ("story", "both"):
        parts.append(f"<domain_description>\n{story}\n</domain_description>")
    if variant in ("questions", "both"):
        qs = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))
        parts.append(f"The ontology must make these competency questions answerable:\n"
                     f"<competency_questions>\n{qs}\n</competency_questions>")
    else:
        parts.append("No competency questions are given; return an empty question_coverage list.")
    return "\n\n".join(parts)


def draft_ontology(variant: Literal["story", "questions", "both"], force: bool = False) -> OntologyDraft:
    """Ask Claude for an ontology draft. Cached in data/drafts/<variant>.json (force=True re-asks)."""
    cache = DRAFT_DIR / f"draft_{variant}.json"
    if cache.exists() and not force:
        return OntologyDraft.model_validate_json(cache.read_text(encoding="utf-8"))

    draft = llm.parse(build_prompt(variant), OntologyDraft, system=SYSTEM, effort="high")
    DRAFT_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(draft.model_dump_json(indent=2), encoding="utf-8")
    return draft


# --------------------------------------------------------------------------------------
# 2. Draft -> OWL (Turtle). Code, not the LLM, writes the syntax.
# --------------------------------------------------------------------------------------
_XSD = {"string": XSD.string, "integer": XSD.integer, "decimal": XSD.decimal,
        "date": XSD.date, "boolean": XSD.boolean}


def draft_to_graph(draft: OntologyDraft) -> Graph:
    g = Graph()
    g.bind("d", DRAFT_NS)
    g.bind("owl", OWL)
    for c in draft.classes:
        s = DRAFT_NS[c.name]
        g.add((s, RDF.type, OWL.Class))
        g.add((s, RDFS.comment, RDFLiteral(c.description)))
        if c.parent:
            g.add((s, RDFS.subClassOf, DRAFT_NS[c.parent]))
    for p in draft.object_properties:
        s = DRAFT_NS[p.name]
        g.add((s, RDF.type, OWL.ObjectProperty))
        g.add((s, RDFS.domain, DRAFT_NS[p.domain]))
        g.add((s, RDFS.range, DRAFT_NS[p.range]))
        g.add((s, RDFS.comment, RDFLiteral(p.description)))
        if p.transitive:
            g.add((s, RDF.type, OWL.TransitiveProperty))
        if p.functional:
            g.add((s, RDF.type, OWL.FunctionalProperty))
    for p in draft.datatype_properties:
        s = DRAFT_NS[p.name]
        g.add((s, RDF.type, OWL.DatatypeProperty))
        g.add((s, RDFS.domain, DRAFT_NS[p.domain]))
        g.add((s, RDFS.range, _XSD[p.datatype]))
        g.add((s, RDFS.comment, RDFLiteral(p.description)))
    return g


def save_turtle(draft: OntologyDraft, variant: str) -> Path:
    path = DRAFT_DIR / f"draft_{variant}.ttl"
    draft_to_graph(draft).serialize(path, format="turtle")
    return path


# --------------------------------------------------------------------------------------
# 3. Sanity checks: does the draft reference terms it never defined?
# --------------------------------------------------------------------------------------
def dangling_references(draft: OntologyDraft) -> list[str]:
    """The schema guarantees the *shape*, not the *meaning*. Check internal consistency in code."""
    classes = {c.name for c in draft.classes}
    terms = classes | {p.name for p in draft.object_properties} | {p.name for p in draft.datatype_properties}
    problems = []
    for c in draft.classes:
        if c.parent and c.parent not in classes:
            problems.append(f"class {c.name}: parent '{c.parent}' is not defined")
    for p in draft.object_properties:
        for end, cls in (("domain", p.domain), ("range", p.range)):
            if cls not in classes:
                problems.append(f"{p.name}: {end} '{cls}' is not defined")
    for p in draft.datatype_properties:
        if p.domain not in classes:
            problems.append(f"{p.name}: domain '{p.domain}' is not defined")
    for qc in draft.question_coverage:
        for t in qc.terms_used:
            if t not in terms:
                problems.append(f"question '{qc.question[:40]}...': uses undefined term '{t}'")
    return problems


# --------------------------------------------------------------------------------------
# 4. Align draft terms with the reference ontology (ontology matching)
# --------------------------------------------------------------------------------------
class TermMatch(BaseModel):
    reference_term: str
    draft_term: str | None = Field(description="Best matching draft term, or null if the draft has nothing similar")
    relation: Literal["equivalent", "draft_is_broader", "draft_is_narrower", "related", "none"]
    note: str = Field(description="One short sentence; empty if equivalent")


class Alignment(BaseModel):
    matches: list[TermMatch] = Field(description="Exactly one entry per reference term")


def _terms_listing(kind_items) -> str:
    return "\n".join(f"- {kind}: {name} ({detail})" for kind, name, detail in kind_items)


def reference_terms(onto: MyOntology) -> list[tuple[str, str, str]]:
    out = [("class", c.name, f"parent={','.join(c.parents) or '-'}") for c in onto.classes.values()]
    out += [("object property", p.name, f"{p.domain} -> {p.range}") for p in onto.object_properties]
    out += [("datatype property", p.name, f"on {p.domain}") for p in onto.datatype_properties]
    return sorted(out)


def draft_terms(draft: OntologyDraft) -> list[tuple[str, str, str]]:
    out = [("class", c.name, f"parent={c.parent or '-'}") for c in draft.classes]
    out += [("object property", p.name, f"{p.domain} -> {p.range}") for p in draft.object_properties]
    out += [("datatype property", p.name, f"on {p.domain}") for p in draft.datatype_properties]
    return sorted(out)


def align(draft: OntologyDraft, onto: MyOntology, variant: str, force: bool = False) -> Alignment:
    """Ask Claude to match each reference term to the draft. Names differ ('Part' vs 'Component'),
    so exact string matching would badly underestimate the overlap."""
    cache = DRAFT_DIR / f"alignment_{variant}.json"
    if cache.exists() and not force:
        return Alignment.model_validate_json(cache.read_text(encoding="utf-8"))
    prompt = (
        "Match each term of the REFERENCE ontology to the closest term in the DRAFT ontology.\n"
        "Judge by meaning (and domain/range), not by spelling.\n\n"
        f"<reference>\n{_terms_listing(reference_terms(onto))}\n</reference>\n\n"
        f"<draft>\n{_terms_listing(draft_terms(draft))}\n</draft>"
    )
    result = llm.parse(prompt, Alignment, effort="medium")
    cache.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result


def exact_overlap(draft: OntologyDraft, onto: MyOntology) -> set[str]:
    ref = {n.lower() for _, n, _ in reference_terms(onto)}
    return {n for _, n, _ in draft_terms(draft) if n.lower() in ref}


def summarize(draft: OntologyDraft, onto: MyOntology, alignment: Alignment) -> dict:
    found = [m for m in alignment.matches if m.relation in ("equivalent", "draft_is_broader", "draft_is_narrower")]
    matched_draft = {m.draft_term for m in alignment.matches if m.draft_term}
    return {
        "classes": len(draft.classes),
        "object props": len(draft.object_properties),
        "datatype props": len(draft.datatype_properties),
        "exact name matches": len(exact_overlap(draft, onto)),
        "reference terms covered (by meaning)": f"{len(found)}/{len(alignment.matches)}",
        "draft terms not in reference": len([t for _, t, _ in draft_terms(draft) if t not in matched_draft]),
        "questions claimed answerable": f"{sum(q.answerable for q in draft.question_coverage)}/{len(draft.question_coverage)}"
        if draft.question_coverage else "n/a",
        "dangling references": len(dangling_references(draft)),
    }
