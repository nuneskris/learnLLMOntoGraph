# Ontology changelog

`ontology/supply_chain.ttl` is always the **current** version. Older versions are frozen in `ontology/versions/`
so the notebooks that teach them stay reproducible.

## v0.3 (decisions g, h, j from the extraction experiment)
- **Added** `validFrom` (date) on `SupplyAgreement`. Agreements are versioned: when terms change, a *new*
  agreement is created with its own `validFrom`, and the old one is kept. *Why:* the email changes the cell lead time
  from 21 to 28 days "effective 1 April 2026". Both values are true, at different times. (decision h)
- **Changed** `stores` domain from `Warehouse` to `Facility`. *Why:* the story says the Lyon plant keeps buffer
  stock; the strict domain made the extractor drop a true fact. (decision j)
- **Changed** `leadTimeDays`, `quantity`, `shipDate`, `status` (and new `validFrom`) to functional (one value each).
  *Why:* lets validation (the validation experiment) detect conflicting values. `name` stays multi-valued: things have aliases
  ("VoltCells Ltd" / "VoltCells Sp. z o.o."). (decision g)

Frozen copy of v0.2: `ontology/versions/v0.2/` (used by notebook 03).

*Clarification added in the question-answering experiment (comment only, no structural change):* the `validFrom` comment now states the rule
"an agreement without validFrom applies from the start until a newer version takes over". The rule was previously
only inside hand-written queries; now the LLM that writes queries can read it from the ontology.

## v0.2 (merge from the drafting experiment)
Merged from the LLM drafts in the drafting experiment:
- **Removed** `Location` and the `country` text attribute.
- **Added** `City` and `Country` classes, and `inCountry` (City → Country, functional).
  `locatedIn` now points to `City`. *Why:* CQ7/CQ8 ("facilities in which countries", "shipments from Poland") become graph walks instead of text matching.
- **Changed** `carries` to functional: a shipment carries one item type. *Why:* v0.1 let a shipment carry many items
  but have one `quantity`, so it was ambiguous which item the quantity belonged to. The flaw was found by the LLM draft.

Not merged (no competency question needs them): Distributor, Carrier, Certification, bill-of-materials lines.
Naming style kept: generic `name`, active verbs (`operates`, not `operatedBy`).

## v0.1 (the ontology experiment)
Hand-built baseline. `SupplyAgreement` + property chain for `supplies` (decision 1).
Used by notebooks 01 and 02 (`ontology/versions/v0.1/`).
