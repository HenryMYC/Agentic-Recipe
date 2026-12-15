# -*- coding: utf-8 -*-
"""
LLM wrappers: robust JSON calls with retries.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, List

from .utils import safe_load_json_obj
from . import prompts


logger = logging.getLogger(__name__)
usage: ContextVar[dict | None] = ContextVar("llm_usage", default=None)


@dataclass
class LLMConfig:
    # Router config (small output)
    router_max_new_tokens: int = 384
    router_temperature: float = 0.0
    router_top_p: float = 1.0
    router_do_sample: bool = False
    router_retries: int = 2

    # Selector config (small output)
    selector_max_new_tokens: int = 384
    selector_temperature: float = 0.0
    selector_top_p: float = 1.0
    selector_do_sample: bool = False
    selector_retries: int = 2


def llm_chat(
    tokenizer: Any,
    model: Any,
    messages: List[Dict[str, str]],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
) -> str:
    import torch
    from transformers import GenerationConfig

    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

    gen_cfg = GenerationConfig(
        max_new_tokens=int(max_new_tokens),
        do_sample=bool(do_sample),
        temperature=float(temperature),
        top_p=float(top_p),
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    counters = usage.get()
    if counters is not None:
        counters["calls"] += 1
        counters["input_tokens"] += int(inputs["input_ids"].shape[-1])
    with torch.no_grad():
        out = model.generate(**inputs, generation_config=gen_cfg)

    if counters is not None:
        counters["output_tokens"] += int(out.shape[-1] - inputs["input_ids"].shape[-1])
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
    return (text or "").strip()


def _call_json_with_retries(
    tokenizer: Any,
    model: Any,
    messages: List[Dict[str, str]],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    retries: int,
    log_prefix: str,
) -> Dict[str, Any]:
    for attempt in range(retries + 1):
        raw = llm_chat(
            tokenizer,
            model,
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
        )
        obj = safe_load_json_obj(raw)
        logger.info("[%s attempt=%s valid=%s]", log_prefix, attempt, obj is not None)
        if obj is not None:
            return obj

        # Retry: append a strict reminder
        messages = list(messages) + [
            {
                "role": "user",
                "content": (
                    "你上一次输出不是一个完整 JSON（或包含了多余文本）。"
                    "请现在只输出一个完整 JSON 对象：以 { 开头，以 } 结尾，且不要输出任何其它内容。"
                ),
            }
        ]

    logger.warning("[%s failed]", log_prefix)
    return {}  # caller handles fallback


def llm_router(
    tokenizer: Any,
    model: Any,
    *,
    user_text: str,
    ctx: str,
    cfg: LLMConfig,
    allowed_intents: set[str],
) -> Dict[str, Any]:
    messages = prompts.build_router_messages(user_text, ctx=ctx)
    obj = _call_json_with_retries(
        tokenizer,
        model,
        messages,
        max_new_tokens=cfg.router_max_new_tokens,
        temperature=cfg.router_temperature,
        top_p=cfg.router_top_p,
        do_sample=cfg.router_do_sample,
        retries=cfg.router_retries,
        log_prefix="router",
    )

    intent = obj["intent"].strip() if isinstance(obj.get("intent"), str) else "other"
    if intent not in allowed_intents:
        intent = "other"

    pantry = obj.get("pantry") if isinstance(obj.get("pantry"), list) else []
    taboos = obj.get("taboos") if isinstance(obj.get("taboos"), list) else []

    parsed = {
        "intent": intent,
        "dish_query": obj["dish_query"].strip() if isinstance(obj.get("dish_query"), str) else "",
        "pantry": [x for x in pantry if isinstance(x, str)],
        "taboos": [x for x in taboos if isinstance(x, str)],
        "wants_new": bool(obj.get("wants_new", False)),
        "raw": obj.get("raw", None),
    }
    return parsed


def llm_select_recipes(
    tokenizer: Any,
    model: Any,
    *,
    user_text: str,
    taboos: str,
    pantry: str,
    candidates_json: str,
    cfg: LLMConfig,
) -> Dict[str, Any]:
    messages = prompts.build_selector_messages(
        user_text,
        taboos=taboos,
        pantry=pantry,
        candidates_json=candidates_json,
    )
    obj = _call_json_with_retries(
        tokenizer,
        model,
        messages,
        max_new_tokens=cfg.selector_max_new_tokens,
        temperature=cfg.selector_temperature,
        top_p=cfg.selector_top_p,
        do_sample=cfg.selector_do_sample,
        retries=cfg.selector_retries,
        log_prefix="selector",
    )
    return obj
