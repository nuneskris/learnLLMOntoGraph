"""Extraction experiment: ontology-guided extraction of facts from text.

The central idea: the extraction *form* (Pydantic schema) and the extraction *prompt* are both
GENERATED FROM THE ONTOLOGY. Change supply_chain.ttl and the LLM's allowed vocabulary changes with it.
"""
from __future__ import annotations

import datetime as dt
import re
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, create_model
from rdflib import RDF, XSD, Graph, Literal as RDFLiteral, Namespace

from myontograph import llm
from myontograph.ontology import PROJECT_ROOT, MyOntology

DOMAIN_DIR = PROJECT_ROOT / "data" / "domain"
EXTRACT_DIR = PROJECT_ROOT / "data" / "extracted"
SC = Namespace("http://example.org/supplychain#")
EX = Namespace("http://example.org/data#")


# --------------------------------------------------------------------------------------
# 1. Which ontology terms may the LLM use?
# --------------------------------------------------------------------------------------
def extraction_vocabulary(onto: MyOntology) -> dict:
    """Classes, relations and attributes the extractor may use, plus what we leave out and why.

    We extract only *base* facts. Inverse and chain-derived properties are left out: they can be
    computed from base facts (by a reasoner or a query), and asking the LLM for them invites inconsistency.
    """
    relations, excluded = [], {}
    for p in sorted(onto.object_properties, key=lambda p: p.name):
        if p.inverse_of:
            excluded[p.name] = f"inverse of '{p.inverse_of}' (computed, not extracted)"
        elif p.chain:
            excluded[p.name] = f"derived from {' -> '.join(p.chain)} (computed, not extracted)"
        else:
            relations.append(p.name)
    return {
        "classes": sorted(onto.classes),
        "relations": relations,
        "attributes": sorted(p.name for p in onto.datatype_properties),
        "excluded": excluded,
    }


# --------------------------------------------------------------------------------------
# 2. Build the extraction form (Pydantic) from the ontology
# --------------------------------------------------------------------------------------
def build_schema(onto: MyOntology) -> type[BaseModel]:
    v = extraction_vocabulary(onto)
    ClassName = Literal[tuple(v["classes"])]        # e.g. Literal["City", "Country", ...]
    RelationName = Literal[tuple(v["relations"])]
    AttributeName = Literal[tuple(v["attributes"])]

    Entity = create_model(
        "Entity",
        id=(str, Field(description="Short snake_case id, unique within this extraction, e.g. 'voltcells'")),
        name=(str, Field(description="The entity's name as a person would say it")),
        type=(ClassName, Field(description="The MOST SPECIFIC ontology class that fits")),
    )
    Relation = create_model(
        "Relation",
        subject=(str, Field(description="id of the subject entity")),
        predicate=(RelationName, Field(description="Ontology relation")),
        object=(str, Field(description="id of the object entity")),
        evidence=(str, Field(description="Short verbatim quote from the text that states this fact")),
    )
    Attribute = create_model(
        "Attribute",
        subject=(str, Field(description="id of the entity")),
        property=(AttributeName, Field(description="Ontology attribute")),
        value=(str, Field(description="Normalized value: integers as plain digits (20000), dates as YYYY-MM-DD")),
        evidence=(str, Field(description="Short verbatim quote from the text that states this fact")),
    )
    return create_model(
        "Extraction",
        entities=(list[Entity], ...),
        relations=(list[Relation], ...),
        attributes=(list[Attribute], ...),
    )


# --------------------------------------------------------------------------------------
# 3. Build the prompt from the ontology
# --------------------------------------------------------------------------------------
SYSTEM = """You extract facts from documents into a knowledge graph that follows a fixed ontology.
Rules:
- Use only the classes, relations and attributes of the ontology below. Never invent new ones.
- Create one entity for each real-world thing the text mentions that fits an ontology class.
- Type each entity with the most specific class the text supports.
- Extract only facts the text states or directly implies. Do not guess or add outside knowledge.
- Every relation and attribute needs an evidence quote copied from the text.
- If the text contains no fact for some part of the ontology, simply extract nothing for it."""


def describe_ontology(onto: MyOntology) -> str:
    """The ontology rendered as plain text for the prompt."""
    v = extraction_vocabulary(onto)
    lines = ["CLASSES (indented = subclass of the line above):"]
    children = defaultdict(list)
    for c in onto.classes.values():
        children[c.parents[0] if c.parents else None].append(c.name)

    def walk(parent, depth):
        for name in sorted(children[parent]):
            lines.append(f"{'  ' * depth}- {name}: {onto.classes[name].comment}")
            walk(name, depth + 1)

    walk(None, 0)
    lines.append("\nRELATIONS (subject class -> object class):")
    for name in v["relations"]:
        p = onto.properties[name]
        once = " [at most one per subject]" if "Functional" in p.characteristics else ""
        lines.append(f"- {name}: {p.domain} -> {p.range}{once}. {p.comment}".rstrip())
    lines.append("\nATTRIBUTES (on class, datatype):")
    for name in v["attributes"]:
        p = onto.properties[name]
        lines.append(f"- {name} (on {p.domain or 'any class'}, {p.range}). {p.comment}".rstrip())
    return "\n".join(lines)


def build_prompt(text: str, onto: MyOntology, known_entities: list[dict] | None = None) -> str:
    parts = [f"<ontology>\n{describe_ontology(onto)}\n</ontology>"]
    if known_entities:
        listing = "\n".join(f"- {e['id']} ({e['type']}): {e['name']}" for e in known_entities)
        parts.append(
            "These entities already exist in the knowledge graph. If the document refers to one of them "
            "(even under a different name), reuse its id exactly. Create new ids only for new things.\n"
            f"<known_entities>\n{listing}\n</known_entities>")
    parts.append(f"<document>\n{text}\n</document>")
    parts.append("Extract all facts from the document that fit the ontology.")
    return "\n\n".join(parts)


# --------------------------------------------------------------------------------------
# 4. Run the extraction (cached)
# --------------------------------------------------------------------------------------
def read_document(name: str) -> str:
    return (DOMAIN_DIR / name).read_text(encoding="utf-8")


def extract(text: str, onto: MyOntology, run_id: str, known_entities: list[dict] | None = None,
            force: bool = False, cache_dir: Path | None = None) -> BaseModel:
    """Ask Claude to extract facts. Cached in data/extracted/<run_id>.json (or in cache_dir)."""
    schema = build_schema(onto)
    cache = (cache_dir or EXTRACT_DIR) / f"{run_id}.json"
    if cache.exists() and not force:
        return schema.model_validate_json(cache.read_text(encoding="utf-8"))
    result = llm.parse(build_prompt(text, onto, known_entities), schema, system=SYSTEM, effort="high")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result


# --------------------------------------------------------------------------------------
# 5. Convert to RDF triples, and basic mechanical checks
# --------------------------------------------------------------------------------------
def _typed_literal(value: str, range_: str | None):
    """Convert the LLM's string to the attribute's datatype. Raises ValueError if it doesn't fit."""
    if range_ == "integer":
        return RDFLiteral(int(value), datatype=XSD.integer)
    if range_ == "date":
        return RDFLiteral(dt.date.fromisoformat(value), datatype=XSD.date)
    return RDFLiteral(value, datatype=XSD.string)


def to_graph(result: BaseModel, onto: MyOntology) -> tuple[Graph, list[str]]:
    """Extraction -> RDF graph. Returns the graph and a list of mechanical problems found on the way."""
    g = Graph()
    g.bind("sc", SC)
    g.bind("ex", EX)
    ids = {e.id for e in result.entities}
    problems = []
    for e in result.entities:
        g.add((EX[e.id], RDF.type, SC[e.type]))
        g.add((EX[e.id], SC.name, RDFLiteral(e.name, datatype=XSD.string)))
    for r in result.relations:
        missing = [x for x in (r.subject, r.object) if x not in ids]
        if missing:
            problems.append(f"relation {r.subject} -{r.predicate}-> {r.object}: unknown id(s) {missing}")
            continue
        g.add((EX[r.subject], SC[r.predicate], EX[r.object]))
    for a in result.attributes:
        if a.subject not in ids:
            problems.append(f"attribute {a.subject}.{a.property}: unknown id '{a.subject}'")
            continue
        try:
            g.add((EX[a.subject], SC[a.property], _typed_literal(a.value, onto.properties[a.property].range)))
        except ValueError:
            problems.append(f"attribute {a.subject}.{a.property} = '{a.value}': not a valid "
                            f"{onto.properties[a.property].range}")
    return g, problems


def entity_list(result: BaseModel) -> list[dict]:
    return [{"id": e.id, "name": e.name, "type": e.type} for e in result.entities]


# --------------------------------------------------------------------------------------
# 6. Entity resolution helpers: is "acme" the same thing as "acme_bikes"?
# --------------------------------------------------------------------------------------
_GENERIC = {"plant", "warehouse", "cell", "cells", "agreement", "supply", "agr", "the", "for", "in", "of"}


def _tokens(e: dict) -> set[str]:
    words = set(re.findall(r"[a-z0-9]+", f"{e['name']} {e['id']}".lower()))
    return {w for w in words if w not in _GENERIC and (len(w) >= 3 or w.isdigit())}


def types_compatible(a: str, b: str, onto: MyOntology) -> bool:
    """Same class, or one is a superclass of the other (an Organization may be the same thing as a Manufacturer)."""
    return a == b or a in onto.ancestors(b) or b in onto.ancestors(a)


def likely_duplicates(known: list[dict], new: list[dict], onto: MyOntology) -> list[tuple[dict, dict]]:
    """Pairs (known, new) with different ids that probably denote the same thing:
    compatible types AND at least one shared distinctive word. A cheap heuristic, good enough to show the problem."""
    known_ids = {k["id"] for k in known}
    pairs = []
    for n in new:
        if n["id"] in known_ids:
            continue
        for k in known:
            if types_compatible(k["type"], n["type"], onto) and _tokens(k) & _tokens(n):
                pairs.append((k, n))
    return pairs


def merge(graphs: list[Graph]) -> Graph:
    g = Graph()
    g.bind("sc", SC)
    g.bind("ex", EX)
    for part in graphs:
        for t in part:
            g.add(t)
    return g


def multi_valued(g: Graph) -> dict[tuple[str, str], list[str]]:
    """(subject, attribute) pairs that have more than one value: candidates for conflicts."""
    values = defaultdict(set)
    for s, p, o in g:
        if isinstance(o, RDFLiteral) and p != SC.name:
            values[(str(s).split("#")[-1], str(p).split("#")[-1])].add(str(o))
    return {k: sorted(v) for k, v in values.items() if len(v) > 1}
