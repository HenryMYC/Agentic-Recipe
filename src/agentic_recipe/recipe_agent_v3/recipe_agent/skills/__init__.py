"""Discover bundled manifests only. No user paths or dynamic code from prompts."""

from contextlib import contextmanager
from functools import lru_cache
from importlib import import_module
from importlib.resources import files
import json
import re

from ..tools import ToolError

PLANNERS = ("auto", "greedy", "beam", "exact")
ROOT = files(__package__)


def validate(specs):
    routes = {}
    for key, item in specs.items():
        if (
            not re.fullmatch("[a-z][a-z-]*", key)
            or key != item["name"]
            or not re.fullmatch(r"\d+\.\d+\.\d+", item["version"])
            or set(item["tools"]) - {"search_recipes", "get_recipe", "get_substitution"}
            or not all(item[k] for k in ("input", "output", "intents", "description"))
        ):
            raise ValueError(f"invalid manifest {key}")
        for intent in item["intents"]:
            if intent in routes:
                raise ValueError(f"duplicate route {intent}")
            routes[intent] = key

    def visit(name, stack):
        if name in stack or name not in specs:
            raise ValueError(f"invalid dependency {name}")
        for dep in specs[name]["requires"]:
            visit(dep, stack + (name,))

    for name in specs:
        visit(name, ())
    return routes


def discover():
    specs = {}
    for path in sorted(ROOT.iterdir(), key=lambda p: p.name):
        manifest = path.joinpath("manifest.json")
        if manifest.is_file():
            specs[path.name] = json.loads(manifest.read_text(encoding="utf8"))
    return specs, validate(specs)


SPECS, ROUTES = discover()


@lru_cache(maxsize=12)
def instructions(name, detailed=False, *, knowledge=False):
    if name not in SPECS:
        raise ToolError("unknown_skill")
    path = ROOT.joinpath(name)
    text = path.joinpath("SKILL.md").read_text(encoding="utf8").split("---", 2)[2].strip()
    if detailed:
        text += "\n" + path.joinpath("references").joinpath("rules.md").read_text(encoding="utf8").strip()
    if knowledge and SPECS[name].get("knowledge_reference") == "references/knowledge.md":
        text += (
            "\n" + path.joinpath("references").joinpath("knowledge.md").read_text(encoding="utf8").strip()
        )
    return text


class Skills:
    def __init__(self, planner="auto", max_depth=2, *, knowledge=False):
        if planner not in PLANNERS:
            raise ValueError("unknown planner")
        self.planner = planner
        self.knowledge = knowledge
        self.max_depth = max_depth
        self.stack = []
        self.events = []
        self.plan = None

    def check_tool(self, tool):
        if self.stack and tool not in SPECS[self.stack[-1]]["tools"]:
            raise ToolError("skill_tool_denied")

    @contextmanager
    def use(self, intent):
        name = ROUTES.get(intent)
        if not name:
            raise ToolError("unknown_skill")
        if len(self.stack) >= self.max_depth or name in self.stack:
            raise ToolError("skill_depth")
        if self.stack and name not in SPECS[self.stack[-1]]["requires"]:
            raise ToolError("skill_dependency")
        try:
            guide = instructions(name, knowledge=True) if self.knowledge else instructions(name)
            module = import_module(f".{name}.scripts.run", __package__)
        except (OSError, ImportError, IndexError) as exc:
            raise ToolError("skill_resource") from exc
        self.events.append(
            dict(name=name, version=SPECS[name]["version"], depth=len(self.stack) + 1, chars=len(guide))
        )
        self.stack.append(name)
        try:
            yield module
        finally:
            self.stack.pop()
