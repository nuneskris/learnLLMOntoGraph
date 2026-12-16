# learnLLMOntoGraph

A hands-on learning project: **how LLMs, OWL ontologies and property graphs fit together**,
using a deliberately simple supply-chain domain. The technology is the focus, not the domain.

```
supply_chain.ttl (OWL) ──► mapping layer (Python) ──► extraction schema ──► LLM (Claude) extracts from text
        │                                                              │
        └──────────── validation (domain / range / functional) ◄───────┘
                                     │
                                     ▼
                            Neo4j  ◄── LLM: question → Cypher → grounded answer
```

* **Ontology (OWL)**: the contract. Defines the allowed classes, relationships and rules.
* **LLM (Claude)**: drafts ontologies, extracts facts that fit the ontology, and turns questions into graph queries.
* **Property graph (Neo4j)**: stores and queries the facts.

## Decisions made so far
| Decision | Choice |
|---|---|
| Ontology language | OWL (Turtle files, `rdflib` + `owlrl`) |
| Graph store | Neo4j 5 Community in Docker |
| OWL → graph mapping | Our own Python code (no n10s plugin), so every rule is visible |
| LLM | Claude API (`claude-opus-5-5`) |
| Format | Jupyter notebooks, one per experiment |
| Domain | Simple supply chain |
| Edge attributes (lead time) | Modeled properly: `SupplyAgreement` class + OWL property chain deriving `supplies` |
| Neo4j labels | All ancestor labels + shared `:Entity` base label; graph is rebuildable from sources + ontology |
| LLM input for ontology drafting | Both raw domain text and competency questions |
| Drafting-experiment merges → ontology v0.2 | City→Country, single-item shipments; no Distributor/Carrier/Certification/BOM lines (see `ontology/CHANGELOG.md`) |
| Extraction vocabulary | Base facts only; derived (`supplies`) and inverse (`suppliedBy`) relations are computed, not extracted |
| Extraction-experiment decisions → ontology v0.3 | Provenance + flag conflicts, `validFrom` agreement versions, any Facility may store items |
| Validation | SHACL shapes generated from OWL; validate before any inference; human decisions stored in `data/validated/decisions.json` |
| Neo4j mapping | `SupplyAgreement` is a node (k); `SUPPLIES` materialized from the property chain, indirect components via path queries (l); provenance as `sources`/`evidence` properties (m); only validated data is loaded (n) |
| Question answering | Schema context generated from the ontology (+ example values) (o); read-only with two locks: keyword check + read transaction (p); evaluated on the 8 competency questions against reference queries (q); answers cite sources (r); one retry on error (s) |
| GraphRAG vs. plain RAG | Derived relationships inherit sources (t); compared with all-documents-in-the-prompt and vector RAG (u); a 22-document corpus generated from a hand-written scenario (v); 8 structured + 5 narrative/hybrid questions, graded against a hand-written answer key (w); corpus graph in a second Neo4j (x); conflicts settled by a logged *newest document wins* policy (y) |

## Roadmap
| # | Experiment | Status |
|---|---|---|
| 1 | **Ontology**: hand-built OWL ontology + reasoning (`notebooks/01_ontology_basics.ipynb`) | ✅ |
| 2 | **Drafting**: LLM drafts an ontology → compare with the hand-built one (`notebooks/02_llm_drafts_ontology.ipynb`) | ✅ |
| 3 | **Extraction**: ontology-guided extraction, OWL → Pydantic schema → Claude structured output (`notebooks/03_ontology_guided_extraction.ipynb`) | ✅ |
| 4 | **Validation**: SHACL generated from OWL, provenance, conflict resolution (`notebooks/04_validation.ipynb`) | ✅ |
| 5 | **Neo4j**: OWL → Neo4j mapping + loading (`notebooks/05_load_into_neo4j.ipynb`) | ✅ |
| 6 | **Question answering**: text-to-Cypher with the ontology as schema context, safety, evaluation (`notebooks/06_ask_in_plain_english.ipynb`) | ✅ |
| 7 | **GraphRAG**: GraphRAG vs. all documents in the prompt vs. vector RAG, on a 22-document corpus (`notebooks/07_graphrag_vs_rag.ipynb`) | ✅ |

Each experiment ends with **🧭 Decisions taken**: what was decided, why, and which later experiment builds on it.

## Setup
```powershell
uv sync                         # creates .venv and installs dependencies
copy .env.example .env          # then add your ANTHROPIC_API_KEY (needed from the drafting experiment on)
docker compose up -d            # two Neo4j databases (needed from the Neo4j experiment on):
                                #   small graph  -> http://localhost:7474 (bolt 7687)
                                #   corpus graph -> http://localhost:7475 (bolt 7688, GraphRAG experiment)
uv run jupyter lab              # open notebooks/
```

## Layout
```
ontology/            supply_chain.ttl (current version), CHANGELOG.md, versions/v0.1/ (frozen baseline + examples)
data/domain/         input documents (story, email) and competency questions
data/drafts/         Drafting experiment: LLM ontology drafts (cached)
data/extracted/      Extraction experiment: extracted facts as JSON + Turtle (cached)
data/validation/     Validation experiment: test file of deliberately bad facts
data/validated/      Validation experiment: the validated graph, provenance, decisions, Claude proposals
data/qa/             Question-answering experiment: cached Claude calls (Cypher, answers, judgements)
data/corpus/         GraphRAG experiment: scenario + answer key (hand-written), generated documents, extractions,
                     validated corpus graph, embeddings, cached Claude answers
src/myontograph/     reusable code: ontology.py, llm.py, drafting.py, extraction.py, validation.py, graphdb.py, qa.py, graphrag.py
notebooks/           one notebook per experiment
docker-compose.yml   Neo4j (two databases)
```
