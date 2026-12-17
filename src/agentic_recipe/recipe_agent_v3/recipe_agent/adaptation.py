"""Route explicit edits; verify proposals against reviewed, version-bound recipe edits."""

from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
import json
import re

from .food_filter import canonical_food, candidate_violates_taboos
from .tools import ToolError


@dataclass(frozen=True)
class Edit:
    dish: str
    old: str
    new: str
    remaining: str


def parse_edit(text):
    clauses = re.split("[，,。；;！!？?]", text)
    for i, clause in enumerate(clauses):
        clause = clause.strip()
        if not re.search(r"换成|替换为|改用|去掉|去除|不放|不加", clause):
            continue
        if clause.startswith(("不放", "不加")) and (i == 0 or re.search("怎么做|做法|推荐|菜单", text)):
            continue
        if re.search("第.+道.*换成|保留|换成.+菜谱", clause):
            continue
        match = re.fullmatch(r"(.*?)(?:把|将)(.{1,12}?)(?:替?换成|替换为|改用)(.{1,12}?)", clause)
        if not match:
            match = re.fullmatch(r"(.*?)(?:去掉|去除|不放|不加)(.{1,12}?)()", clause)
        if not match:
            match = re.fullmatch(r"(.*?)(?:里的|中的)(.{1,12}?)(?:换成|替换为)(.{1,12}?)", clause)
        if not match:
            continue
        prefix, old, new = match.groups()
        if "里的" in old or "中的" in old:
            prefix, old = re.split("里的|中的", old, maxsplit=1)
        prefix = re.sub(r"^(?:我想做|想做|请帮我|帮我|请|给|把|做)", "", prefix)
        prefix = re.sub(r"(?:里的?|中的?|的|可以|能不能)$", "", prefix)
        rest = clauses[:i] + clauses[i + 1 :]
        if (
            not prefix
            and i
            and re.fullmatch(r"(?!.*(?:不吃|忌口|过敏|喜欢|有|不加|不放)).{2,18}", clauses[i - 1])
        ):
            prefix = re.sub(r"^(?:我想做|做|想做)", "", clauses[i - 1])
            rest.pop(i - 1)
        if prefix in {"这道", "这道菜", "它", "这个", "能不能", "可以"}:
            prefix = ""
        old, new = (
            canonical_food(re.sub(r"(?:可以吗|行吗|好吗|怎么做|吗|吧)$", "", x.strip())) for x in (old, new)
        )
        return Edit(prefix, old, new, "，".join(rest))
    return None


# Recipe-specific, manually reviewed transformations. Positions are one-based.
RULES = {
    (102, "蒜", "姜"): ("姜拌黄瓜", {1: "黄瓜拍碎切段，姜切末。", 2: "用盐、醋和姜末拌匀黄瓜。"}),
    (122, "牛奶", "水"): ("水煮香蕉燕麦粥", {1: "水与燕麦小火煮至浓稠。"}),
    (105, "葱", ""): ("番茄炒蛋", {1: "番茄切块，鸡蛋打散。", 3: "鸡蛋回锅，加盐翻匀。"}),
    (121, "葱", ""): ("土豆焖鸡翅", {2: "放入生抽和水焖煮，加入土豆，煮至鸡翅熟透、土豆绵软。"}),
    (101, "花生", ""): ("醋拌黄瓜", {2: "加醋和少许盐拌匀。"}),
}


@lru_cache(maxsize=1)
def originals():
    rows = json.loads(files(__package__).joinpath("demo_recipes.json").read_text(encoding="utf8"))
    return {
        row["id"]: dict(
            name=row.get("dish", row["name"]), ingredients=row["ingredients"], steps=row["steps"]
        )
        for row in rows
    }


def verify(proposal, edit, tools, state):
    catalog = getattr(tools.source, "catalog", None)
    rid = proposal["source_id"]
    if (
        rid not in tools.eligible_ids
        or (tools.index_version != "demo-v1" and not catalog)
        or proposal["index_version"] != tools.index_version
    ):
        raise ToolError("invalid_edit_source")
    source = tools.call("get_recipe", ids=[rid])[rid]
    allergies = [f.entity for f in tools.memory.facts if f.category == "allergy"]
    if candidate_violates_taboos(source, allergies)[0]:
        raise ToolError("taboo")
    if not edit.dish and (state.last_recipe_ids != [rid] or state.index_version != tools.index_version):
        raise ToolError("invalid_edit_source")
    if catalog:
        from ...knowledge.catalog import title_key

        if edit.dish and title_key(edit.dish) not in {
            title_key(source["name"]),
            title_key(source.get("original_title", "")),
        }:
            raise ToolError("invalid_edit_source")
        expected = tools.call("get_substitution", sources={rid: source}, old=edit.old, new=edit.new).get(
            rid
        )
        if not expected or proposal != dict(expected, index_version=tools.index_version):
            raise ToolError("edit_mismatch")
        if candidate_violates_taboos(proposal, [*state.taboos, edit.old], state.exceptions)[0]:
            raise ToolError("taboo")
        return dict(
            recipe_id=rid,
            index_version=tools.index_version,
            step_ids=expected["changed_steps"],
            kind="original_before_edit",
        )
    if edit.dish and edit.dish not in accepted_titles().get(rid, ()):
        raise ToolError("invalid_edit_source")
    rule = RULES.get((rid, edit.old, edit.new))
    if source != originals().get(rid) or not rule:
        raise ToolError("invalid_edit_source")
    name, patch = rule
    before = source["ingredients"]
    after = [edit.new if edit.old in x else x for x in before if edit.new or edit.old not in x]
    steps = [patch.get(i, step) for i, step in enumerate(source["steps"], 1)]
    if proposal != dict(
        source_id=rid,
        index_version=tools.index_version,
        name=name,
        removed=edit.old,
        added=edit.new,
        ingredients=after,
        steps=steps,
        changed_steps=sorted(patch),
    ):
        raise ToolError("edit_mismatch")
    if candidate_violates_taboos(proposal, [*state.taboos, edit.old], state.exceptions)[0]:
        raise ToolError("taboo")
    return dict(
        recipe_id=rid,
        index_version=tools.index_version,
        step_ids=sorted(patch),
        kind="original_before_edit",
    )


def describe(proposal):
    change = (
        f"用{proposal['added']}替换{proposal['removed']}"
        if proposal["added"]
        else f"去掉{proposal['removed']}"
    )
    steps = " ".join(f"第{i}步 {s}" for i, s in enumerate(proposal["steps"], 1))
    return f"改做建议（基于原菜谱 #{proposal['source_id']}，{change}）\n{proposal['name']} · {'、'.join(proposal['ingredients'])}\n{steps}"


@lru_cache(maxsize=1)
def accepted_titles():
    rows = json.loads(files(__package__).joinpath("demo_recipes.json").read_text(encoding="utf8"))
    return {row["id"]: {row["name"], row.get("dish", row["name"]), *row.get("aliases", [])} for row in rows}


def is_edit_reply(text):
    return any(text in names for names in accepted_titles().values())
