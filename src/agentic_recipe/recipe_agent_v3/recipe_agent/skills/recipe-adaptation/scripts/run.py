"""Propose a change without modifying the source menu or user profile."""

from ....adaptation import RULES
from ....food_filter import candidate_violates_taboos


def propose(edit, state, tools):
    if edit.dish:
        with tools.skills.use("search") as search:
            sources, _ = search.find(tools, state, edit.dish, source_only=True, expand=False)
        ids = [row["recipe_id"] for row in sources]
    elif len(state.last_recipe_ids) == 1 and state.index_version == tools.index_version:
        ids = state.last_recipe_ids
    else:
        return None, "clarify", "请指定要修改的菜名。"
    if not ids:
        return None, "no_solution", "没有找到指定的原菜谱。"
    catalog = getattr(tools.source, "catalog", None)
    if catalog:
        allergies = [f.entity for f in tools.memory.facts if f.category == "allergy"]
        sources = {
            rid: ref
            for rid, ref in tools.lookup(ids[:4]).items()
            if not candidate_violates_taboos(ref, allergies)[0]
        }
        if sources:
            patches = tools.call("get_substitution", sources=sources, old=edit.old, new=edit.new)
            for rid in ids:
                patch = patches.get(rid)
                if (
                    patch
                    and not candidate_violates_taboos(patch, [*state.taboos, edit.old], state.exceptions)[0]
                ):
                    return dict(patch, index_version=tools.index_version), "ok", ""
        return None, "no_solution", "缺少可核验的替换规则或存在饮食限制，请换一道菜。"
    rid = next((rid for rid in ids if (rid, edit.old, edit.new) in RULES), None)
    if not rid or tools.index_version != "demo-v1":
        return None, "no_solution", "没有与原菜谱匹配的改做规则，无法可靠地修改这项食材。"
    source = tools.lookup([rid])[rid]
    allergies = [f.entity for f in tools.memory.facts if f.category == "allergy"]
    if candidate_violates_taboos(source, allergies)[0]:
        return None, "no_solution", "原菜谱涉及过敏限制，请改选其他菜谱。"
    name, changes = RULES[rid, edit.old, edit.new]
    ingredients = [edit.new if edit.old in x else x for x in source["ingredients"]]
    steps = list(source["steps"])
    for index, step in changes.items():
        if index > len(steps):
            from ....tools import ToolError

            raise ToolError("invalid_edit_source")
        steps[index - 1] = step
    proposal = dict(
        source_id=rid,
        index_version=tools.index_version,
        name=name,
        removed=edit.old,
        added=edit.new,
        ingredients=[x for x in ingredients if x],
        steps=steps,
        changed_steps=sorted(changes),
    )
    if candidate_violates_taboos(proposal, [*state.taboos, edit.old], state.exceptions)[0]:
        return None, "no_solution", "修改后仍与有效忌口冲突，未提交改做建议。"
    return proposal, "ok", ""
