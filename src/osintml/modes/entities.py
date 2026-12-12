"""entities - find people, organisations and places with spaCy named-entity recognition.

Ported from level2_pretrained/extract_entities.py.
"""

from __future__ import annotations

import time

from ..config import settings_for
from ..console import die, heading, note, say, short
from ..io import limit_rows, load_posts
from ..models import load_spacy, show_ner_types
from ..options import add_list_option
from ..report import Section, posts_table
from . import Result

NAME = "entities"
HELP = "Find people, organisations, places and dates mentioned in posts"
DESCRIPTION = """\
Uses a spaCy named-entity recognition (NER) model to tag people, organisations,
places, dates and more, then counts the most mentioned ones. --search prints
every post that mentions one entity.

EXAMPLES
  osintml entities posts.csv
  osintml entities posts.csv --types PERSON ORG
  osintml entities --list                       # the entity types you can use
  osintml entities posts.csv --search "Contoso Bank"
  osintml entities report.txt --spacy-model en_core_web_md

OUTPUT  one row per entity found + a counts file (mentions and posts per entity)
"""
DATA = True
OUTPUTS = {"entities": "output", "counts": "counts_output"}
MODELS = [("spacy_model", "spacy")]
PROMPTS = [("types", "Entity types to keep", "list"),
           ("search", "Show posts mentioning this entity ('' = none)", "str")]


def add_arguments(p):
    g = p.add_argument_group("entities")
    g.add_argument("--spacy-model", help="spaCy model (download with: python -m spacy download NAME)")
    g.add_argument("--types", nargs="*", metavar="TYPE",
                   help="entity types to keep (--list shows them)")
    add_list_option(g, "list the entity types you can use, then stop")
    g.add_argument("--keep-columns", nargs="*", metavar="COLUMN",
                   help="columns copied into the output if present")
    g.add_argument("--search", metavar="ENTITY", help="show posts mentioning this entity")
    g.add_argument("--top-n", type=int, help="most common entities to print per type")
    g.add_argument("--counts-output", help="entity counts file ('' = don't save)")


def run(cfg) -> Result | None:
    if getattr(cfg, "_list", False):     # triage runs this mode without it
        # A bare --types is empty here, so show the ones from the settings.
        selected = cfg.types or settings_for(NAME, cfg._builtin, cfg._file_cfg)["types"]
        show_ner_types(cfg.spacy_model, selected, "--types")
        return None
    if not cfg.types:
        die("--types needs at least one entity type. Run  osintml entities --list  to see them.")
    import pandas as pd

    nlp = load_spacy(cfg.spacy_model)
    df, col = load_posts(cfg)
    df = limit_rows(df, cfg.max_posts, cfg.sample)

    known = set(nlp.get_pipe("ner").labels) if "ner" in nlp.pipe_names else set()
    unknown = [t for t in cfg.types if t not in known]
    if unknown:
        note(f"this model has no {unknown} entities. It knows: {sorted(known)}")
    wanted = set(cfg.types)

    keep = [c for c in (cfg.keep_columns or []) if c in df.columns]
    rows = []
    start = time.time()
    for i, doc in enumerate(nlp.pipe(df[col], batch_size=256)):
        for ent in doc.ents:
            if ent.label_ in wanted:
                rows.append({"row": i, **{c: df.at[i, c] for c in keep},
                             "entity": ent.text.strip(), "type": ent.label_})
    say(f"Found {len(rows):,} entities in {time.time() - start:.1f} seconds")
    if not rows:
        die("No entities found. Try more --types, or check the --text-column.")

    entities = pd.DataFrame(rows)
    counts = (entities.groupby(["type", "entity"]).agg(mentions=("row", "size"),
                                                         posts=("row", "nunique"))
              .reset_index().sort_values(["type", "mentions"], ascending=[True, False]))

    heading("Most mentioned:")
    for label in cfg.types:
        top = counts[counts["type"] == label].head(cfg.top_n)
        if len(top):
            listing = ", ".join(f"{e} ({n})" for e, n in zip(top["entity"], top["mentions"]))
            say(f"  {label:<7} {listing}")

    sections = [Section("Named entities").facts({
        "Entities found": f"{len(entities):,} in {len(df):,} posts",
        "Types": ", ".join(cfg.types)}).table(
        counts.groupby("type", sort=False).head(cfg.top_n),
        f"Most mentioned (top {cfg.top_n} per type)")]

    if cfg.search:
        ids = set(entities[entities["entity"].str.lower() == cfg.search.lower()]["row"])
        hits = df.loc[sorted(ids)]
        heading(f"{len(hits)} posts mention '{cfg.search}':")
        for _, row in hits.head(25).iterrows():
            extra = " ".join(str(row[c]) for c in keep if c != "post_id")
            say(f"  {extra:<35} {short(row[col], 70)}")
        sections.append(Section(f"Posts mentioning '{cfg.search}'").text(
            f"{len(hits)} posts.").table(posts_table(hits, col)))

    return Result(frames={"entities": entities, "counts": counts}, summary=sections,
                  models_used=[cfg.spacy_model], rows_in=len(df))
