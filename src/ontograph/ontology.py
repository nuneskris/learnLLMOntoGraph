"""Load an OWL ontology (Turtle) and describe it as plain Python objects.

Later modules build on this: the same description drives the LLM extraction
schema (Module 3), validation (Module 4) and the OWL -> Neo4j mapping (Module 5).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rdflib import OWL, RDF, RDFS, Graph, URIRef
from rdflib.collection import Collection

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ONTOLOGY_DIR = PROJECT_ROOT / "ontology"          # current version: ontology/supply_chain.ttl
V01_DIR = ONTOLOGY_DIR / "versions" / "v0.1"       # frozen baseline used by notebooks 01 and 02
V02_DIR = ONTOLOGY_DIR / "versions" / "v0.2"       # frozen version used by notebook 03


@dataclass
class OntClass:
    iri: URIRef
    name: str
    parents: list[str] = field(default_factory=list)
    comment: str = ""


@dataclass
class OntProperty:
    iri: URIRef
    name: str
    kind: str  # "object" | "datatype"
    domain: str | None = None
    range: str | None = None
    characteristics: list[str] = field(default_factory=list)  # Transitive, Functional, ...
    inverse_of: str | None = None
    chain: list[str] = field(default_factory=list)  # owl:propertyChainAxiom, e.g. [hasAgreement, coversPart]
    comment: str = ""


@dataclass
class Ontology:
    graph: Graph
    classes: dict[str, OntClass]
    properties: dict[str, OntProperty]

    @property
    def object_properties(self) -> list[OntProperty]:
        return [p for p in self.properties.values() if p.kind == "object"]

    @property
    def datatype_properties(self) -> list[OntProperty]:
        return [p for p in self.properties.values() if p.kind == "datatype"]

    def ancestors(self, cls: str) -> list[str]:
        """All superclasses of `cls`, nearest first (what Neo4j would need as extra labels)."""
        out, todo = [], list(self.classes[cls].parents)
        while todo:
            c = todo.pop(0)
            if c not in out:
                out.append(c)
                todo.extend(self.classes[c].parents if c in self.classes else [])
        return out


def local_name(term) -> str:
    s = str(term)
    return s.rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def load_ontology(path: str | Path = ONTOLOGY_DIR / "supply_chain.ttl") -> Ontology:
    g = Graph()
    g.parse(path, format="turtle")

    def comment(s) -> str:
        return str(g.value(s, RDFS.comment) or "")

    classes: dict[str, OntClass] = {}
    for c in g.subjects(RDF.type, OWL.Class):
        if not isinstance(c, URIRef):
            continue
        classes[local_name(c)] = OntClass(
            iri=c,
            name=local_name(c),
            parents=sorted(local_name(p) for p in g.objects(c, RDFS.subClassOf) if isinstance(p, URIRef)),
            comment=comment(c),
        )

    characteristic_types = {
        OWL.TransitiveProperty: "Transitive",
        OWL.FunctionalProperty: "Functional",
        OWL.SymmetricProperty: "Symmetric",
        OWL.InverseFunctionalProperty: "InverseFunctional",
    }
    properties: dict[str, OntProperty] = {}
    for kind, rdf_type in (("object", OWL.ObjectProperty), ("datatype", OWL.DatatypeProperty)):
        for p in g.subjects(RDF.type, rdf_type):
            dom, rng, inv = g.value(p, RDFS.domain), g.value(p, RDFS.range), g.value(p, OWL.inverseOf)
            chain_head = g.value(p, OWL.propertyChainAxiom)  # an RDF list: (p1 p2 ...)
            properties[local_name(p)] = OntProperty(
                chain=[local_name(x) for x in Collection(g, chain_head)] if chain_head else [],
                iri=p,
                name=local_name(p),
                kind=kind,
                domain=local_name(dom) if dom else None,
                range=local_name(rng) if rng else None,
                characteristics=sorted(v for t, v in characteristic_types.items() if (p, RDF.type, t) in g),
                inverse_of=local_name(inv) if inv else None,
                comment=comment(p),
            )

    return Ontology(graph=g, classes=classes, properties=properties)


def print_class_tree(onto: Ontology) -> None:
    children: dict[str | None, list[str]] = {}
    for c in onto.classes.values():
        for parent in c.parents or [None]:
            children.setdefault(parent, []).append(c.name)

    def walk(node: str | None, depth: int) -> None:
        for child in sorted(children.get(node, [])):
            print("    " * depth + ("└─ " if depth else "") + child)
            walk(child, depth + 1)

    walk(None, 0)
