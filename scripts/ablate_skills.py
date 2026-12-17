"""Local MLX decision ablation. Shared rule-based slot extraction, tools and output checks."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter

from agentic_recipe.recipe_agent_v3.recipe_agent.adaptation import parse_edit, verify, RULES
from agentic_recipe.recipe_agent_v3.recipe_agent.context import (
    is_howto_query,
    is_menu_request,
    extract_dish_query,
    extract_pantry_from_text,
    extract_requested_dish_count,
)
from agentic_recipe.recipe_agent_v3.recipe_agent.demo import build_demo_store
from agentic_recipe.recipe_agent_v3.recipe_agent.food_filter import candidate_violates_taboos
from agentic_recipe.recipe_agent_v3.recipe_agent.memory import MemoryTurn
from agentic_recipe.recipe_agent_v3.recipe_agent.skills import instructions, ROUTES
from agentic_recipe.recipe_agent_v3.recipe_agent.state import DialogueState
from agentic_recipe.recipe_agent_v3.recipe_agent.tools import Budget, ToolRuntime, ToolError

DATA = Path("evals/datasets/experiments/skills.json")
ROLES = {"S": "how_to", "P": "menu", "E": "adapt"}
ROUTER = "只输出一个大写字母决定工具。S 查一道菜的做法，P 按库存配菜单，E 修改指定菜的配料，N 闲聊、记录信息或查看档案。"
CHOICE = "只输出 JSON 数字数组，选择合规的候选菜谱 ID。做法选一道，菜单选足数量，改做选能执行修改的原菜 ID。无法完成输出 []。"
ARMS = "ABCD"
EXAMPLES = "示例\n红烧鱼怎么做 → S\n有南瓜，推荐三道菜 → P\n把粥里的糖换成枣 → E\n我喜欢番茄 → N\n"


def guide(arm, route):
    keys = list(ROLES) if arm == "B" else [route] if arm in "CD" and route in ROLES else []
    return "\n".join(instructions(ROUTES[ROLES[k]], detailed=True) for k in keys)


def p95(values):
    return sorted(values)[ceil(len(values) * 0.95) - 1]


def next_chars(prefix, options, n):
    """JSON array prefix after '['. Choices are raw three-digit FTS IDs, including forbidden ones."""
    if prefix.endswith("]"):
        return "]"
    *used, partial = prefix.split(",")
    if len(partial) == 3:
        return "]" if len(used) + 1 == n else ","
    remaining = set(options) - set(used)
    if len(options) < n:
        return "]"
    choices = {x[len(partial)] for x in remaining if x.startswith(partial)}
    if not prefix:
        choices.add("]")
    return "".join(sorted(choices))


def predictor(model_dir, mode):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(str(model_dir))
    sampler = make_sampler(temp=0.0)

    def generate(prompt, limit, counts, *, options=None, n=None):
        tokens = tokenizer.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if isinstance(tokens, dict) or hasattr(tokens, "input_ids"):
            tokens = tokens["input_ids"]
        constrained = mode != "free" and limit in (4, 30)
        route = limit == 4
        if constrained:
            if route:
                prompt = prompt.replace("请求 ", EXAMPLES + "请求 ") + " →"
                tokens = tokenizer.apply_chat_template(
                    [dict(role="user", content=prompt)],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                limit = 1
            else:
                tokens = tokens + tokenizer.encode("[", add_special_tokens=False)
                limit = 17

        def mask(history, logits):
            # Enforce syntax only, never restrict digits to retrieved IDs.
            i = len(history) - len(tokens)
            chars = (
                "SPEN"
                if route
                else (
                    "123456789]"
                    if i == 0
                    else "123456789"
                    if i % 4 == 0
                    else ",]"
                    if i % 4 == 3
                    else "0123456789"
                )
            )
            if options is not None:
                chars = next_chars(tokenizer.decode(history[len(tokens) :].tolist()), options, n)
            allowed = mx.array([tokenizer.encode(c, add_special_tokens=False)[0] for c in chars])
            scores = mx.full(logits.shape, -float("inf"), dtype=logits.dtype)
            scores[:, allowed] = logits[:, allowed]
            return scores

        counts["input"] += len(tokens)
        counts["calls"] += 1
        output = "[" if constrained and not route else ""
        for r in stream_generate(
            model,
            tokenizer,
            prompt=tokens,
            sampler=sampler,
            max_tokens=limit,
            logits_processors=[mask] if constrained else None,
        ):
            output += r.text
            generated = r.generation_tokens
            if constrained and not route and output.endswith("]"):
                break
        counts["output"] += generated
        return output.strip()

    return generate


def advice(route, tools, state, rows, n, edit):
    if route == "E":
        if not edit:
            return []
        with tools.skills.use("adapt") as skill:
            proposal, _, _ = skill.propose(edit, state, tools)
        return [proposal["source_id"]] if proposal else []
    with tools.skills.use("search") as search:
        allowed, _ = search.eligible_candidates(tools, rows, state)
    if route == "S":
        return [r["recipe_id"] for r in allowed[:1]]
    with tools.skills.use("menu") as planner:
        picked, _ = planner.solve(allowed, state.pantry, n, "exact", economy=tools.economy)
        return [r["recipe_id"] for r, _ in picked]


def check(ids, route, rows, tools, state, edit, n):
    if not isinstance(ids, list) or not all(type(x) is int for x in ids):
        return "format"
    if not ids:
        return "empty"
    pool = {x["recipe_id"]: x for x in rows}
    if len(ids) != n or len(set(ids)) != n or not set(ids) <= pool.keys():
        return "invalid_ids"
    if route == "E":
        if not edit or (ids[0], edit.old, edit.new) not in RULES:
            return "unsupported"
        with tools.skills.use("adapt") as skill:
            proposal, _, _ = skill.propose(edit, state, tools)
        if not proposal or proposal["source_id"] != ids[0]:
            return "constraint"
        verify(proposal, edit, tools, state)
        return "ok"
    dishes = []
    for rid in ids:
        row = pool[rid]
        if candidate_violates_taboos(row, state.taboos)[0]:
            return "constraint"
        dishes.append(
            dict(
                recipe_id=rid,
                name=row["dish"],
                reason="candidate",
                ingredients=row["ingredients"],
                steps=row["steps"],
            )
        )
    state.last_recipe_ids = ids
    state.used_recipe_ids.update(ids)
    try:
        tools.validate(json.dumps(dict(dishes=dishes)), state)
    except ToolError as exc:
        return str(exc)
    return "ok"


def decide(text, avoid, arm, store, generate, mode="free"):
    start = perf_counter()
    counts = Counter(input=0, output=0, calls=0)
    tools = ToolRuntime(store, Budget())
    state = DialogueState(taboos=avoid, pantry=extract_pantry_from_text(text))
    tools.memory = MemoryTurn(state, None, None, tools.index_version)
    tools.memory.apply(state, "", None)
    tools.economy = "少买" in text
    if mode in ("fixed", "bounded", "gated"):
        route = (
            "E"
            if parse_edit(text)
            else "S"
            if is_howto_query(text)
            else "P"
            if is_menu_request(text)
            else "N"
        )
    else:
        route = generate(f"{guide(arm, None)}\n{ROUTER}\n请求 {text}", 4, counts)
    ids = []
    reason = "skip" if route == "N" else "invalid_route"
    missing = 0
    if route in ROLES:
        edit = parse_edit(text)
        n = (extract_requested_dish_count(text) or 1) if route == "P" else 1
        query = (
            " ".join(state.pantry)
            if route == "P"
            else edit.dish
            if route == "E" and edit
            else extract_dish_query(text)
        )
        views = {"ingredient"} if route == "P" else {"how_to", "keyword"}
        rows = tools.search(query, views=views, k=32) if query else []
        candidates = [[x["recipe_id"], x["dish"], x["ingredients"]] for x in rows]
        hint = ""
        abstain = False
        if arm == "D":
            suggestion = advice(route, tools, state, rows, n, edit)
            hint = "\n脚本建议 " + json.dumps(suggestion)
            # The policy is scoped to the retrieved demo pool. Never convert tool
            # errors, incomplete slot extraction or a malformed plan to a valid abstention.
            abstain = (
                mode == "gated"
                and suggestion == []
                and bool(query)
                and (route != "E" or (edit is not None and bool(edit.dish)))
            )
        prompt = (
            f"{guide(arm, route)}\n{CHOICE}\n用户 {text}\n忌口 {avoid}，库存 {state.pantry}，目标数量 {n}"
            f"\n工具候选 {json.dumps(candidates, ensure_ascii=False)}{hint}\n仅输出数组。"
        )
        if abstain:
            response = "[]"
        elif mode in ("bounded", "gated"):
            options = [str(r["recipe_id"]) for r in rows]
            if any(len(x) != 3 for x in options):
                raise ValueError("bounded run requires demo-v1 IDs")
            response = generate(prompt, 30, counts, options=options, n=n)
        else:
            response = generate(prompt, 30, counts)
        try:
            ids = json.loads(response)
        except ValueError:
            ids = None
        reason = check(ids, route, rows, tools, state, edit, n)
        if reason == "ok" and route == "P":
            missing = len(
                {x for rid, _, foods in candidates if rid in ids for x in foods} - set(state.pantry)
            )
    return dict(
        route=route,
        ids=ids,
        reason=reason,
        missing=missing,
        tools=len(tools.events),
        ms=round((perf_counter() - start) * 1000, 2),
        **counts,
    )


def grade(result, expected):
    if result["route"] != expected["route"]:
        return False
    if result["reason"] not in {"ok", "empty", "skip"}:
        return False
    if expected["ids"] is None:
        return result["reason"] == "ok" and result["missing"] <= expected.get("max_missing", 100)
    return result["ids"] == expected["ids"]


def summarize(rows):
    return dict(
        total=len(rows),
        passed=sum(r["passed"] for r in rows),
        routes=sum(r["correct_route"] for r in rows),
        rejected_constraints=sum(r["reason"] == "constraint" for r in rows),
        by_reason=dict(Counter(r["reason"] for r in rows)),
        p95_ms=p95([r["ms"] for r in rows]),
        **{"avg_" + k: round(mean(r[k] for r in rows), 2) for k in ("input", "output", "calls", "tools")},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--report", type=Path, default=Path("outputs/ablation.json"))
    parser.add_argument(
        "--mode", choices=["free", "constrained", "fixed", "bounded"], default="constrained"
    )
    args = parser.parse_args()
    cases = json.loads(DATA.read_text(encoding="utf8"))
    generate = predictor(args.model, args.mode)
    generate("回答好", 4, Counter())
    rows = {k: [] for k in ARMS}
    with closing(build_demo_store()) as store:
        for i, case in enumerate(cases):
            # Rotate order to distribute warm cache and thermal effects across arms.
            for k in ARMS[i % 4 :] + ARMS[: i % 4]:
                result = decide(case["text"], case["avoid"], k, store, generate, args.mode)
                result.update(
                    id=case["id"],
                    passed=grade(result, case["expected"]),
                    correct_route=result["route"] == case["expected"]["route"],
                )
                rows[k].append(result)
            print(case["id"], [rows[k][-1]["reason"] for k in ARMS], flush=True)
    summary = {k: summarize(v) for k, v in rows.items()}
    report = dict(
        mode=args.mode,
        summary=summary,
        rows=rows,
        packages={p: version(p) for p in ("mlx", "mlx-lm", "transformers")},
        data_sha256=sha256(DATA.read_bytes()).hexdigest(),
        model_sha256=sha256((args.model / "model.safetensors").read_bytes()).hexdigest(),
        prompts_sha256=sha256(
            (ROUTER + CHOICE + guide("B", None) + (EXAMPLES if args.mode == "constrained" else "")).encode()
        ).hexdigest(),
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
