"""Deterministic graders. Only observations and labels enter this module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentic_recipe.recipe_agent_v3.recipe_agent.renderer import try_parse_agent_json


@dataclass
class Observation:
    raw: str
    state: dict
    before: set[int]
    intent: str | None = None
    events: list[dict] = field(default_factory=list)
    evidence: dict[int, dict] = field(default_factory=dict)

    lookup_ids: set[int] = field(default_factory=set)
    corpus: bool = False

    @property
    def retrieved(self):
        return {rid for event in self.events for rid in event["ids"]}


@dataclass(frozen=True)
class Failure:
    stage: str
    check: str
    message: str


def grade_state(expected: dict, state: dict):
    for key, wanted in expected.items():
        if key in {"pantry", "taboos"}:
            for item in wanted:
                if item not in state[key]:
                    yield Failure("state", key, f"{key} 未记录{item}")
            continue
        if key in {"pantry_equals", "taboos_equals"}:
            actual = state[key.removesuffix("_equals")]
            ok = set(actual) == set(wanted)
        elif key == "used_recipe_ids_min_size":
            actual = len(state["used_recipe_ids"])
            ok = actual >= wanted
        elif key in {"pending_slots", "used_recipe_ids"}:
            actual = state[key]
            ok = set(actual) == set(wanted)
        else:
            actual = state[key]
            ok = actual == wanted
        if not ok:
            yield Failure("state", key, f"{key} 期望 {wanted}，实际 {actual}")


def grade_tools(tools: dict, obs: Observation):
    names = {e["tool"] for e in obs.events}
    n = len(obs.events)
    for name in tools.get("required", []):
        if name not in names:
            yield Failure("tools", "required", f"缺少调用 {name}")
    for name in tools.get("forbidden", []):
        if name in names:
            yield Failure("tools", "forbidden", f"不应调用 {name}")
    if n < tools.get("min_calls", 0) or n > tools.get("max_calls", float("inf")):
        yield Failure("tools", "calls", f"调用次数 {n} 超出范围")
    if "views" in tools and (not n or any(set(e["views"]) != set(tools["views"]) for e in obs.events)):
        yield Failure("tools", "views", f"检索视图与 {tools['views']} 不符")
    if "query_equals" in tools and (not n or any(e["query"] != tools["query_equals"] for e in obs.events)):
        yield Failure("tools", "query_equals", f"实际检索参数不等于 {tools['query_equals']}")
    for word in tools.get("query_contains", []):
        if not any(word in e["query"] for e in obs.events):
            yield Failure("tools", "query_contains", f"检索参数缺少{word}")


def grade_retrieval(labels: dict, obs: Observation):
    if not labels:
        return
    ids = obs.retrieved
    if not any(e["outcome"] in {"ok", "empty"} for e in obs.events):
        yield Failure("retrieval", "missing", "没有有效召回记录")
        return
    if labels.get("empty") and ids:
        yield Failure("retrieval", "empty", "预期空召回")
    if "any_of" in labels and not ids.intersection(labels["any_of"]):
        yield Failure("retrieval", "any_of", "未召回任一标注候选")
    if missing := set(labels.get("all_of", [])) - ids:
        yield Failure("retrieval", "all_of", f"召回缺少 {sorted(missing)}")


def valid_dish(d: Any) -> bool:
    return (
        isinstance(d, dict)
        and isinstance(d.get("name"), str)
        and bool(d["name"].strip())
        and type(d.get("recipe_id")) is int
        and isinstance(d.get("reason", ""), str)
        and all(
            isinstance(d.get(key), list) and all(isinstance(v, str) for v in d[key])
            for key in ("ingredients", "steps")
        )
    )


def grade_output(out: dict, obs: Observation):
    parsed = try_parse_agent_json(obs.raw)
    if parsed is None and obs.raw.lstrip().startswith(("{", "[")):
        yield Failure("output", "format", "返回的菜谱 JSON 无效")
    dishes = parsed["dishes"] if parsed else []
    if "reply_contains" in out and out["reply_contains"] not in obs.raw:
        yield Failure("output", "reply_contains", f"输出缺少 {out['reply_contains']}")
    if "reply_contains_any" in out and not any(word in obs.raw for word in out["reply_contains_any"]):
        yield Failure("output", "reply_contains_any", "未给出预期说明")
    if "dish_count" in out and len(dishes) != out["dish_count"]:
        yield Failure("output", "dish_count", f"期望 {out['dish_count']} 道菜，返回 {len(dishes)} 道")
    if not all(valid_dish(d) for d in dishes):
        yield Failure("output", "schema", "菜谱字段或来源 ID 无效")
        return
    names = [d["name"] for d in dishes]
    ids = [d["recipe_id"] for d in dishes]
    if dishes and ids != obs.state["last_recipe_ids"]:
        yield Failure("state", "last_recipe_ids", "返回 ID 与会话状态不一致")
    if len(ids) != len(set(ids)):
        yield Failure("output", "duplicate_id", "同一个菜谱 ID 重复出现")
    for key, actual in (("recipe_ids", ids), ("names", names)):
        if key in out and actual != out[key]:
            yield Failure("output", key, f"{key} 期望 {out[key]}，实际 {actual}")
    if "acceptable_recipe_ids" in out and (not ids or not set(ids).issubset(out["acceptable_recipe_ids"])):
        yield Failure("output", "acceptable_recipe_ids", f"结果 {ids} 为空或含未标注的 ID")
    if out.get("unique") and (not names or len(names) != len(set(names))):
        yield Failure("output", "unique", "菜名为空或重复")
    if out.get("fresh") and obs.before.intersection(ids):
        yield Failure("output", "fresh", "换菜仍包含已用 ID")
    if obs.corpus:
        from agentic_recipe.ingredients import normalized
        from agentic_recipe.recipe_agent_v3.recipe_agent.food_filter import candidate_violates_taboos

        for word in out.get("covers", []):
            if not any(
                normalized(word) in normalized(x)
                for ref in obs.evidence.values()
                for x in ref["ingredients"]
            ):
                yield Failure("constraints", "covers", f"菜单未覆盖{word}")
        if any(candidate_violates_taboos(r, out.get("must_exclude", []))[0] for r in obs.evidence.values()):
            yield Failure("constraints", "source_exclude", "原文包含禁用食材")
    for word in out.get("must_exclude", []):
        if any(word in s for d in dishes for s in [d["name"], *d["ingredients"], *d["steps"]]):
            yield Failure("constraints", "must_exclude", f"输出包含禁用项{word}")
    for word in out.get("must_include", []):
        if not any(word in s for d in dishes for s in d["ingredients"]):
            yield Failure("constraints", "must_include", f"未使用{word}")
    if item := out.get("no_false_anchor"):
        for d in dishes:
            if item in d.get("reason", "") and not any(item in x for x in d["ingredients"]):
                yield Failure("constraints", "no_false_anchor", f"理由声称使用了不存在的{item}")
    if out.get("require_evidence"):
        if not dishes:
            yield Failure("evidence", "missing", "未返回带有证据的菜谱")
        for d in dishes:
            rid = d["recipe_id"]
            source = obs.evidence.get(rid)
            if rid not in (obs.retrieved | obs.lookup_ids) or not source:
                yield Failure("evidence", "recipe_id", f"#{rid} 缺少本轮搜索或回查记录，或不在原始库中")
            elif obs.corpus:
                if (
                    d["name"] != source["name"]
                    or d["ingredients"] != source["ingredients"][:16]
                    or d["steps"] not in (source["steps"][:6], source["steps"][:8])
                ):
                    yield Failure("evidence", "content", f"#{rid} 展示内容与原文不符")
            elif any(d[k] != source[k] or not d[k] for k in ("name", "ingredients", "steps")):
                yield Failure("evidence", "content", f"#{rid} 菜名、配料或步骤与来源不符")


def grade_memory(expected, actual):
    for key, wanted in expected.items():
        value = actual.get(key)
        if isinstance(wanted, list):
            wanted = sorted(wanted)
        if value != wanted:
            yield Failure("memory", key, f"{key} 期望 {wanted}，实际 {value}")


def grade(expected: dict, obs: Observation) -> list[Failure]:
    errors = []
    if "intent" in expected and expected["intent"] != obs.intent:
        errors.append(Failure("intent", "intent", f"期望 {expected['intent']}，实际 {obs.intent}"))
    errors.extend(grade_state(expected.get("state", {}), obs.state))
    errors.extend(grade_tools(expected.get("tools", {}), obs))
    errors.extend(grade_retrieval(expected.get("retrieval", {}), obs))
    errors.extend(grade_output(expected.get("output", {}), obs))
    return errors
