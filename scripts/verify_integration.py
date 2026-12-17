"""Recompute the release metrics and compare paired decisions with the Phase 4 archive."""

from pathlib import Path

from agentic_recipe import __version__
from agentic_recipe.RAG.corpus import file_hash
from agentic_recipe.recipe_agent_v3.recipe_agent.api import create_app

from .check_clarifications import check, read
from .eval_product import ARCHIVE_SHA, DEFAULT, FULL, MODES, summarize


CURRENT = Path("docs/reports/release-0.4.1-agent.json")


def verify():
    from importlib.metadata import version

    if version("agentic-recipe") != __version__ or create_app().version != __version__:
        raise ValueError("installed package and API versions disagree")
    if file_hash(DEFAULT) != ARCHIVE_SHA:
        raise ValueError("changed Phase 4 archive")
    old, current = read(DEFAULT), read(CURRENT)
    if summarize(current) != current["summary"]:
        raise ValueError("release metrics changed")
    for field in ("index", "knowledge", "weights", "pool", "vectors"):
        if old[field] != current[field]:
            raise ValueError(f"unpaired {field}")
    check(old)
    check(current)
    # The release fixes are covered by regression tests outside the development set.
    # Any change on that set needs a new, reviewed comparison, even at an equal score.
    count = 0
    for mode in MODES:
        for arm in FULL:
            before = old["runs"][mode][arm]
            after = current["runs"][mode][arm]
            for a, b in zip(before, after, strict=True):
                for key in (
                    "id",
                    "passed",
                    "issues",
                    "statuses",
                    "retrieved",
                    "suggestions",
                    "ids",
                    "decisions",
                ):
                    if a[key] != b[key]:
                        raise ValueError(f"unexpected change in {mode}/{arm}/{a['id']}/{key}")
                count += 1
    if old["edits"] != current["edits"]:
        raise ValueError("changed edit outcomes")
    print(f"Verified {count} paired development task runs and all edit samples on {__version__}")


if __name__ == "__main__":
    verify()
