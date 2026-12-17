"""Validate versioned cases and normalize historical JSON/JSONL test suites."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

ROOT = Path("evals/datasets")
SUITES = {
    "fixed": ROOT / "regression/dialogue.jsonl",
    "fts": ROOT / "regression/retrieval.jsonl",
    "phase2": ROOT / "regression/phase2",
    "memory": ROOT / "regression/memory.jsonl",
    "dev": ROOT / "dev/tasks.jsonl",
}


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@lru_cache
def validator():
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise ImportError("校验 v1 题单需要 python -m pip install '.[eval]'") from exc
    schema = json.loads(files(__package__).joinpath("schemas/case_schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def fixed_candidates():
    return json.loads(files(__package__).joinpath("fixtures/fixed-v1.json").read_text(encoding="utf-8"))


@lru_cache
def inventory(mode: str) -> frozenset[int]:
    if mode == "fixed":
        return frozenset(c["recipe_id"] for c in fixed_candidates())
    resource = files("agentic_recipe.recipe_agent_v3.recipe_agent").joinpath("demo_recipes.json")
    return frozenset(c["id"] for c in json.loads(resource.read_text(encoding="utf-8")))


_ALIASES = {
    "state_pantry_contains": "pantry",
    "state_taboos_contains": "taboos",
    "pending_slots_equals": "pending",
    "dish_count_equals": "count",
    "dishes_unique_names": "unique",
    "output_contains": "reply_contains",
}
_LEGACY = {
    "pantry": "state.pantry",
    "taboos": "state.taboos",
    "pending": "state.pending_slots",
    "last_task_intent_equals": "state.last_task_intent",
    "used_recipe_ids_min_size": "state.used_recipe_ids_min_size",
    "min_retrieval_calls": "tools.min_calls",
    "count": "output.dish_count",
    "fresh": "output.fresh",
    "unique": "output.unique",
    "forbid": "output.must_exclude",
    "must_use": "output.must_include",
    "no_false_anchor": "output.no_false_anchor",
    "reply_contains": "output.reply_contains",
    "recipe_ids": "output.recipe_ids",
    "names": "output.names",
}


def turn_checks(turn: dict) -> dict:
    if "expected" in turn:
        return turn["expected"]
    if not isinstance(turn.get("checks", {}), dict):
        raise ValueError("checks 必须是 JSON 对象")
    flat = {k: v for k, v in turn.items() if k not in {"user", "checks"}}
    flat.update(turn.get("checks", {}))
    result = {}
    for key, value in flat.items():
        key = _ALIASES.get(key, key)
        if key in {"retrieve", "no_retrieval"}:
            if key == "no_retrieval" and not value:
                continue
            field = "required" if key == "retrieve" and value else "forbidden"
            result.setdefault("tools", {})[field] = ["search_recipes"]
        elif key in _LEGACY:
            group, field = _LEGACY[key].split(".")
            result.setdefault(group, {})[field] = value
        else:
            raise ValueError(f"未知断言 {key}")
    return result


def validate_case(case: dict) -> None:
    error = next(validator().iter_errors(case), None)
    if error:
        raise ValueError(f"{case.get('case_id', '?')} {error.json_path} {error.message}")
    cid = case["case_id"]
    mode = case["mode"]
    if mode != "fixed" and "pool" in case:
        raise ValueError(f"{cid} 真实检索不能指定 pool")
    if (
        mode in {"fixed", "fts"}
        and case["dataset_version"] != {"fixed": "fixed-v1", "fts": "demo-v1"}[mode]
    ):
        raise ValueError(f"{cid} 模式与数据版本不符")
    if case["split"] == "holdout" and not case.get("group_id"):
        raise ValueError(f"{cid} 留出集必须标出 group_id")
    allowed = inventory(mode) if mode in ("fixed", "fts") else None
    if "pool" in case:
        if set(case["pool"]) - allowed:
            raise ValueError(f"{cid} pool 中有未知固定候选")
        allowed = set(case["pool"])
    day = 0
    for number, turn in enumerate(case["turns"], 1):
        prefix = f"{cid} 第 {number} 轮"
        expected = turn["expected"]
        if case["category"].startswith("memory_"):
            if mode not in ("fts", "corpus") or not turn.get("actor") or "memory" not in expected:
                raise ValueError(f"{prefix} 记忆用例需要 fts 或 corpus、actor 和 memory 断言")
            if turn.get("day", day) < day:
                raise ValueError(f"{prefix} 日期不能倒退")
            day = turn.get("day", day)
        elif "actor" in turn or "day" in turn or "memory" in expected:
            raise ValueError(f"{prefix} 仅记忆用例支持个人档案和虚拟日期")
        tools = expected.get("tools", {})
        output = expected.get("output", {})
        retrieval = expected.get("retrieval", {})
        if {"covers", "step_source", "suggests"}.intersection(output) and mode != "corpus":
            raise ValueError(f"{prefix} 下厨房断言仅用于 corpus")
        if (
            "status" in expected
            and "memory" in expected
            and expected["status"] != expected["memory"]["status"]
        ):
            raise ValueError(f"{prefix} 回答状态与记忆断言冲突")
        if "covers" in output and not output.get("require_evidence"):
            raise ValueError(f"{prefix} 库存覆盖需要原文证据")
        if "suggests" in output and expected.get("status") != "clarify":
            raise ValueError(f"{prefix} 相似菜名必须先澄清")
        if allowed is not None:
            labels = set(output.get("recipe_ids", [])) | set(output.get("acceptable_recipe_ids", []))
            labels.update(retrieval.get("all_of", []))
            labels.update(retrieval.get("any_of", []))
            if labels - allowed:
                raise ValueError(f"{prefix} 标注了候选库以外的 ID {sorted(labels - allowed)}")
        count = output.get("dish_count")
        for name in ("recipe_ids", "names"):
            if name in output and count is not None and len(output[name]) != count:
                raise ValueError(f"{prefix} {name} 与菜数不符")
        if "acceptable_recipe_ids" in output and (
            "recipe_ids" in output or (count or 0) > len(output["acceptable_recipe_ids"])
        ):
            raise ValueError(f"{prefix} 可接受 ID 与精确 ID 或菜数冲突")
        if (count == 0 or output.get("recipe_ids") == []) and any(
            k in output
            for k in ("must_include", "acceptable_recipe_ids", "require_evidence", "unique", "fresh")
        ):
            raise ValueError(f"{prefix} 零道菜与正向断言冲突")
        if set(output.get("must_include", [])) & set(output.get("must_exclude", [])):
            raise ValueError(f"{prefix} 食材同时要求使用与禁用")
        needs_call = (
            any(k in tools for k in ("required", "min_calls", "views", "query_contains", "query_equals"))
            or retrieval
            or turn.get("faults")
        )
        if needs_call and ("forbidden" in tools or tools.get("max_calls") == 0):
            raise ValueError(f"{prefix} 检索要求冲突")
        if tools.get("min_calls", 0) > tools.get("max_calls", float("inf")):
            raise ValueError(f"{prefix} 调用次数上下限冲突")
        if retrieval.get("empty") and len(retrieval) > 1:
            raise ValueError(f"{prefix} 空召回与命中要求冲突")
        if turn.get("faults") and mode != "fts":
            raise ValueError(f"{prefix} 故障注入只允许在示例库运行")
        if len(turn.get("faults", [])) > tools.get("max_calls", float("inf")):
            raise ValueError(f"{prefix} 注入次数超过调用预算")
        if output.get("fresh") and not (
            count or output.get("recipe_ids") or output.get("acceptable_recipe_ids")
        ):
            raise ValueError(f"{prefix} fresh 需要同时检查非空结果")
        if "forbidden" in tools and output.get("require_evidence"):
            raise ValueError(f"{prefix} 禁止检索时不能要求本轮召回证据")


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"重复字段 {key}")
        result[key] = value
    return result


def _read(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix != ".jsonl":
        return json.loads(text, object_pairs_hook=_unique_keys)
    rows = []
    for idx, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line, object_pairs_hook=_unique_keys))
            except ValueError as exc:
                raise ValueError(f"{path}:{idx} {exc}") from exc
    return rows


def load_cases(path: Path) -> dict:
    if path.is_dir():
        rows = []
        for item in sorted(path.glob("*.jsonl")):
            rows.extend(_read(item))
        raw = rows
    else:
        raw = _read(path)
    data = {"cases": raw} if isinstance(raw, list) else raw
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError("用例集为空或格式不正确")
    cases = data["cases"]
    if not all(isinstance(c, dict) and isinstance(c.get("turns"), list) and c["turns"] for c in cases):
        raise ValueError("每个场景都必须有对话轮次")
    versioned = any(
        "schema_version" in c or any(isinstance(t, dict) and "expected" in t for t in c["turns"])
        for c in cases
    )
    if versioned:
        if set(data) != {"cases"}:
            raise ValueError("v1 只接受 cases 或独立 JSONL，不接受外部候选")
        for case in cases:
            validate_case(case)
        if len({(c["mode"], c["split"], c["dataset_version"]) for c in cases}) != 1:
            raise ValueError("不能混用不同模式、数据划分或数据版本")
        data.update({k: cases[0][k] for k in ("mode", "split", "dataset_version", "schema_version")})
        if data["mode"] == "fixed":
            data["candidates"] = fixed_candidates()
    ids = set()
    for i, case in enumerate(cases, 1):
        cid = case.get("id") or case.get("case_id") or case.get("name") or f"case_{i}"
        if not isinstance(cid, str) or cid in ids:
            raise ValueError(f"{cid} 重复或无效")
        ids.add(cid)
        case["id"] = cid
        for t in case["turns"]:
            if not isinstance(t, dict) or not isinstance(t.get("user"), str) or not t["user"].strip():
                raise ValueError(f"{cid} 存在空输入")
            if not turn_checks(t):
                raise ValueError(f"{cid} 存在没有可计分断言的轮次")
    return data


def check_catalog(root: Path = ROOT) -> dict:
    """Validate files individually, then check case identity and cross-split leakage."""
    ids = set()
    groups = {}
    dialogues = {}
    counts = {}
    for path in sorted(root.rglob("*.jsonl")):
        split = path.relative_to(root).parts[0]
        spec = load_cases(path)
        if split != spec.get("split"):
            raise ValueError(f"{path} 目录和 split 不一致或缺少 schema_version")
        counts[str(path)] = len(spec["cases"])
        for case in spec["cases"]:
            cid = case["id"]
            if cid in ids:
                raise ValueError(f"重复 case_id {cid}")
            ids.add(cid)
            if group := case.get("group_id"):
                if groups.setdefault(group, split) != split:
                    raise ValueError(f"{cid} 的 group_id 跨集合重复")
            # Compare complete scripts, not shared short replies like '黄瓜'.
            key = tuple(
                "".join(c for c in unicodedata.normalize("NFKC", t["user"]).casefold() if c.isalnum())
                for t in case["turns"]
            )
            if dialogues.setdefault(key, split) != split:
                raise ValueError(f"{cid} 对话跨集合重复")
    if not counts:
        raise ValueError("未发现 v1 题单")
    return counts
