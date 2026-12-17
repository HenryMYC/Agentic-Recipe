"""Resolve explicit, scoped memory changes before planning. No model writes to the profile."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
import re

from .context import is_menu_request, is_howto_query, is_swap
from .food_filter import canonical_food, expand_taboos
from .memory_store import Fact, Profile, UserMemory
from .utils import dedup_keep_order, parse_taboos

_HARD = {"allergy", "avoid"}
_TASTE = {"like", "dislike"}
_RELEASE = re.compile(r"(?:现在)?我?(?:可以吃|能吃)(.+?)(?:了)?$|取消(?:对)?(.+?)(?:的)?(?:限制|忌口)$")
_TASTE_RE = re.compile(r"(?:请记住|记住)?我?(?:现在|平时)?(不喜欢|喜欢|偏爱)(?:吃)?(.+)")
_FEEDBACK = re.compile(r"我?(喜欢|不喜欢|接受|拒绝)(?:这道菜|这道|#(\d{1,18}))")
_CANCEL = {"算了", "取消", "不用了", "不确认", "不", "不要", "否"}


def local_day():
    return datetime.now(timezone(timedelta(hours=8))).date()


def _changes(text, today):
    for clause in re.split(r"[，,。；;！!\n]", text):
        clause = clause.strip()
        if not clause or _FEEDBACK.fullmatch(clause):
            continue
        subject = "guest" if re.search(r"朋友|客人|同事|家人|孩子", clause) else "self"
        scope = "persistent"
        if subject == "guest" or re.search(r"这顿|这餐|本餐|这次|本次|暂时", clause):
            scope = "meal"
        elif re.search("今天|今晚|明天", clause):
            scope = "day"
        start = today + timedelta(days=int("明天" in clause))
        clause = re.sub(
            r"^(?:请记住|记住|今天|今晚|明天|这顿|这餐|本餐|这次|本次|暂时|现在|平时|我(?=今天|这顿|今晚|这次|明天|这餐|本餐|本次|暂时))+",
            "",
            clause,
        )
        until = (start + timedelta(days=1)).isoformat() if scope == "day" else None
        if clause.endswith(("吗", "吗？", "吗?", "?", "？")) and not (
            is_menu_request(clause) or is_howto_query(clause)
        ):
            continue
        release = _RELEASE.fullmatch(clause)
        taste = _TASTE_RE.fullmatch(clause)
        if release:
            kind = "allow"
            items = re.split("[、和]", release[1] or release[2])
        elif taste:
            kind = "dislike" if taste[1] == "不喜欢" else "like"
            items = re.split("[、和]", taste[2].removesuffix("了"))
        else:
            kind = "allergy" if "过敏" in clause else "avoid"
            items = parse_taboos(clause)
            if kind == "allergy" and subject == "self":
                scope, until = "persistent", None
        for item in items:
            if item and len(item) <= 16 and not re.search(r"[{}]|怎么做|推荐|这个|换菜", item):
                yield Fact(
                    item, kind, scope, subject, until, starts_on=start.isoformat() if until else None
                )


class MemoryTurn:
    def __init__(self, state, user: UserMemory | None, day: date | None, index_version):
        self.day = day or local_day()
        self.user = user
        self.index = index_version
        owner = user.owner if user else "anonymous"
        if state.memory_owner and state.memory_owner != owner:
            raise ValueError("会话快照与当前用户或记忆库不匹配")
        self.meal = [Fact(**f) for f in state.meal_facts]
        if user:
            self.profile = user.read()
        elif state.anonymous_profile:
            self.profile = Profile.decode(state.memory_version, state.anonymous_profile)
        else:
            self.profile = Profile()
        if state.memory_owner is None:
            # Old files did not distinguish allergies. Keep them local; do not upload old restrictions.
            self.meal.extend(Fact(x, "avoid", "meal", source="legacy") for x in state.taboos)
        state.memory_owner = owner
        if self.profile.version != state.memory_version:
            # A meal exception authorized against an older profile may no longer be appropriate.
            self.meal = [f for f in self.meal if f.category not in {"allow", "exception"}]
        self.original = self.profile.encode()
        self.profile.expire(self.day)
        self.actions = [] if self.original == self.profile.encode() else ["expire"]
        self.restrictions = []
        self.reply = None
        self.status = "ok"

    @property
    def facts(self):
        return self.profile.facts + self.meal

    def _drop(self, predicate):
        self.profile.facts = [f for f in self.profile.facts if not predicate(f)]
        self.meal = [f for f in self.meal if not predicate(f)]

    def _put(self, fact):
        if fact.category in _HARD and fact.subject == "self":
            self._drop(
                lambda f: (
                    f.category == "allow"
                    and f.key == fact.key
                    and (fact.scope == "persistent" or f.scope == "meal" or f.starts_on == fact.starts_on)
                )
                or (f.category == "exception" and fact.key in (f.parent, f.key))
            )
        target = self.meal if fact.scope == "meal" else self.profile.facts
        if fact in target:
            self.actions.append("keep")
            return
        kinds = {fact.category}
        if fact.category in _TASTE:
            kinds = _TASTE
        elif fact.category in {"avoid", "allow"}:
            kinds = {"avoid", "allow"}
        self._drop(
            lambda f: f.subject == fact.subject
            and f.key == fact.key
            and f.scope == fact.scope
            and f.starts_on == fact.starts_on
            and f.category in kinds
        )
        (self.meal if fact.scope == "meal" else self.profile.facts).append(fact)
        self.actions.append("override" if fact.scope != "persistent" else "update")

    def _ask(self, state, kind, label, message, parent=None):
        self.status = "clarify"
        self.reply = message
        self.actions.append("clarify")
        state.pending_memory = dict(kind=kind, entity=label, parent=parent)

    def _allow(self, state, change):
        key = change.key
        if change.subject == "guest":
            self.reply = "保留同行者的限制，请在新会话中重新指定用餐成员。"
            self.status = "clarify"
            return
        related = [
            f
            for f in self.facts
            if f.category in _HARD
            and (not f.starts_on or f.starts_on == (change.starts_on or self.day.isoformat()))
            and (f.key == key or key in expand_taboos([f.entity]))
        ]
        allergy = next((f for f in related if f.category == "allergy"), None)
        if allergy:
            if allergy.subject == "self" and change.scope == "persistent" and allergy.key == key:
                self._ask(
                    state,
                    "allergy",
                    allergy.entity,
                    f"仍保留{allergy.entity}过敏限制。若原记录有误，请单独回复“确认更正{allergy.entity}过敏记录”。",
                )
            else:
                self.reply = "仍有过敏限制，不能临时放行该食材。"
                self.status = "clarify"
                self.actions.append("block")
            return
        if any(f.subject == "guest" for f in related):
            self.status, self.reply = "clarify", "同行者仍有该限制，本餐继续保留。"
            return
        if change.scope == "day" and any(f.scope == "meal" for f in related):
            self.status, self.reply = "clarify", "本餐仍有该限制，请先明确是否更改本餐忌口。"
            return
        broader = next((f for f in related if f.key != key), None)
        if broader:
            self._ask(
                state,
                "exception",
                change.entity,
                f"仍有{broader.entity}限制。仅本餐例外请回复“确认本餐允许{change.entity}”。",
                broader.key,
            )
            return
        if change.scope == "persistent":
            self._drop(
                lambda f: (
                    f.key == key
                    and f.category in {"avoid", "allow"}
                    and (not f.starts_on or f.starts_on == self.day.isoformat())
                )
                or f.parent == key
            )
            self.actions.append("delete" if related else "keep")
            if not related:
                self.reply = f"没有记录需要取消的{change.entity}忌口。"
            else:
                self.reply = f"已取消忌口 {change.entity}。"
        else:
            self._put(change)
            period = change.starts_on or "本餐"
            self.reply = f"仅{period}允许{change.entity}，保留长期记录。"

    def _confirm(self, state, text, pending):
        if text in _CANCEL:
            self.reply = "已取消修改，保留原记录。"
            self.actions.append("keep")
            return True
        kind, key = pending["kind"], pending["entity"]
        expected = {
            "allergy": f"确认更正{key}过敏记录",
            "exception": f"确认本餐允许{key}",
            "erase": "确认清空个人记忆",
        }[kind]
        if text != expected:
            return False
        if pending["version"] != self.profile.version or pending["day"] != self.day.isoformat():
            self.status, self.reply = "clarify", "记忆版本或日期已变化，请重新提出修改。"
            return True
        if kind == "erase":
            self.profile.facts.clear()
            self.profile.feedback.clear()
            self.meal = [f for f in self.meal if f.category not in {"allow", "exception"}]
            self.reply = "已清空个人档案和用餐反馈。"
        elif kind == "allergy":
            self._drop(lambda f: f.subject == "self" and f.category == "allergy" and f.entity == key)
            self.reply = f"已更正{key}过敏记录，其他限制仍然有效。"
        else:
            self._put(Fact(key, "exception", "meal", parent=pending["parent"]))
            self.reply = f"仅本餐允许{key}，保留上级限制。"
        self.actions.append("confirm")
        return True

    def _command(self, state, text):
        pending, state.pending_memory = state.pending_memory, None
        if pending and self._confirm(state, text, pending):
            return True
        if text.startswith(("确认更正", "确认本餐允许", "确认清空个人记忆")):
            self.status, self.reply = "clarify", "没有匹配的待确认操作，请重新提出请求。"
            return True
        if text in {"清空个人记忆", "/forget"}:
            self._ask(state, "erase", "", "如要删除个人档案和反馈，请回复“确认清空个人记忆”。")
            return True
        if text in {"查看我的记忆", "/memory"}:
            labels = {
                "avoid": "忌口",
                "allergy": "过敏",
                "like": "喜欢",
                "dislike": "不喜欢",
                "allow": "允许",
                "exception": "例外",
            }
            scopes = {"day": "当日", "meal": "本餐", "persistent": "长期" if self.user else "会话"}
            self.reply = (
                "当前记录 "
                + (
                    "、".join(
                        f"{'同行者' if f.subject == 'guest' else ''}{f.starts_on or scopes[f.scope]}{labels[f.category]}{f.entity}"
                        for f in self.facts
                    )
                    or "无"
                )
                + f"。反馈 {len(self.profile.feedback)} 条。"
            )
            return True
        forget = re.fullmatch(r"忘记(?:我)?(?:对)?(.+?)的(?:口味)?偏好", text)
        if forget:
            self._drop(lambda f: f.key == canonical_food(forget[1]) and f.category in _TASTE)
            self.actions.append("delete")
            self.reply = "已删除该项口味偏好。"
            return True
        feedback = _FEEDBACK.fullmatch(text)
        if feedback:
            ids = state.last_recipe_ids
            rid = int(feedback[2]) if feedback[2] else (ids[0] if len(ids) == 1 else None)
            if rid not in ids or state.index_version != self.index:
                self.status, self.reply = "clarify", "请用当前菜单中的菜谱 ID 说明反馈，例如“喜欢#107”。"
            else:
                score = 1 if feedback[1] in {"喜欢", "接受"} else -1
                self.profile.feedback.append(
                    dict(recipe_id=rid, index_version=self.index, score=score, day=self.day.isoformat())
                )
                self.profile.feedback = self.profile.feedback[-50:]
                self.actions.append("feedback")
                self.reply = f"已记录对 #{rid} 的反馈，不会据此新增忌口。"
            return True
        return False

    def apply(self, state, text, intent, *, target_date=None):
        command = self._command(state, text.strip("。！! "))
        if not command:
            changes = list(_changes(text, self.day))
            self.restrictions = [f.entity for f in changes if f.category in _HARD]
            allow = {f.key for f in changes if f.category == "allow"}
            conflict = allow & {f.key for f in changes if f.category in _HARD}
            for f in changes:
                if f.category == "allow":
                    continue
                self._put(f)
                if f.category in _TASTE:
                    self.reply = "已更新口味偏好。"
            if conflict:
                self._ask(
                    state,
                    "conflict",
                    "",
                    "同一食材同时被允许和排除，暂按忌口处理。请重新说明是否取消限制。",
                )
                state.pending_memory = None
            else:
                for f in changes:
                    if f.category == "allow":
                        self._allow(state, f)
                        if self.status == "clarify":
                            break
            if self.status == "ok" and (
                intent or is_menu_request(text) or is_howto_query(text) or is_swap(text)
            ):
                self.reply = None
        self.target = self.day.isoformat()
        if "明天" in text:
            self.target = (self.day + timedelta(days=1)).isoformat()
        elif not re.search("今天|今晚", text):
            # Resolve the requested meal before evaluating any daily facts. An old
            # snapshot may be resumed after midnight, never reactivate an expired day.
            if intent == "undo" and state.history:
                target_date = state.history[-1].get("menu_date")
            elif intent in ("replace", "follow_up") or is_swap(text):
                pending = state.pending_menu
                target_date = (pending and pending.target_date) or state.menu_date
            elif (
                not target_date
                and state.pending_intent
                and not (is_menu_request(text) or is_howto_query(text))
            ):
                target_date = state.pending_date
            self.target = max(self.target, target_date or "")
        self._effective(state)
        if state.pending_memory:
            state.pending_memory.update(
                version=self.profile.version + int(self.original != self.profile.encode()),
                day=self.day.isoformat(),
            )

    def _effective(self, state):
        facts = [f for f in self.facts if not f.starts_on or f.starts_on == self.target]
        overrides = {f.key for f in facts if f.category == "allow"}
        meal_overrides = {f.key for f in self.meal if f.category == "allow"}
        active = [
            f
            for f in facts
            if f.category in _HARD
            and not (
                f.category == "avoid"
                and f.subject == "self"
                and (
                    (f.scope == "persistent" and f.key in overrides)
                    or (f.scope == "day" and f.key in meal_overrides)
                )
            )
        ]
        state.taboos = dedup_keep_order([f.entity for f in active])
        state.exceptions = {}
        for exc in self.meal:
            if exc.category == "exception" and not any(
                f.key == exc.parent and (f.category == "allergy" or f.subject == "guest") for f in active
            ):
                state.exceptions.setdefault(exc.parent, []).append(exc.key)
        self.taste = {}
        for scope in ("persistent", "day", "meal"):
            for f in facts:
                if f.scope == scope and f.category in _TASTE:
                    self.taste[f.key] = 1 if f.category == "like" else -1
        self.feedback = {
            f["recipe_id"]: f["score"] for f in self.profile.feedback if f["index_version"] == self.index
        }
        state.meal_facts = [asdict(f) for f in self.meal]

    def rank(self, candidates):
        if not self.taste and not self.feedback:
            return candidates

        def score(c):
            ingredients = " ".join(c["ingredients"])
            preference = sum(
                value
                for word, value in self.taste.items()
                if any(x in ingredients for x in expand_taboos([word]))
            )
            return preference, self.feedback.get(c["recipe_id"], 0)

        return sorted(
            [{**c, "personal": score(c)} for c in candidates], key=lambda c: c["personal"], reverse=True
        )

    def publish(self, state):
        if self.user:
            state.memory_version = self.user.commit(self.profile)
        else:
            state.anonymous_profile = self.profile.encode()
            state.memory_version = self.profile.version + int(self.original != state.anonymous_profile)
        return dict(
            version=state.memory_version,
            actions=self.actions,
            personalized=bool(self.feedback or self.taste),
        )
