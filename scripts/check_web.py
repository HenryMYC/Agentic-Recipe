"""Start a private demo server and exercise the installed application in Chromium."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import json
import secrets
from threading import Thread
from time import monotonic, sleep

from playwright.sync_api import expect, sync_playwright
import uvicorn

from agentic_recipe.recipe_agent_v3.recipe_agent.api import create_app


@contextmanager
def local_server(token=None):
    for key in list(os.environ):
        if key.startswith("RECIPE_"):
            os.environ.pop(key)
    os.environ["RECIPE_MODE"] = "fts"
    if token:
        os.environ["RECIPE_MEMORY_DB"] = ":memory:"
        os.environ["RECIPE_USER_TOKENS"] = json.dumps({"user": token})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        server = uvicorn.Server(uvicorn.Config(create_app(), log_level="warning"))
        thread = Thread(target=server.run, kwargs=dict(sockets=[sock]), daemon=True)
        thread.start()
        deadline = monotonic() + 10
        try:
            while not server.started:
                if not thread.is_alive() or monotonic() > deadline:
                    raise RuntimeError("web server failed to start")
                sleep(0.02)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(5)


def exercise(page, url, out):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on(
        "console", lambda msg: errors.append(msg.text) if "Content Security Policy" in msg.text else None
    )
    page.set_default_timeout(6000)
    page.goto(url, wait_until="networkidle")
    width = page.viewport_size["width"]

    def capture(label):
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if out:
            page.screenshot(path=out / f"{label}-{width}.png")

    def ask(text):
        page.locator("#question").fill(text)
        page.locator("#question").press("Enter")
        expect(page.locator("#question")).to_be_enabled()

    def close():
        page.locator("dialog [data-action=close]").click()

    def sidebar():
        if width < 901:
            page.locator("header [data-action=toggle]").click()

    def fresh():
        sidebar()
        page.locator("[data-action=new]").click()
        expect(page.locator("#home")).to_be_visible()

    expect(page.locator("#mode")).to_contain_text("示例库")
    expect(page.locator("#history")).to_contain_text("还没有对话")
    assert page.evaluate(
        "new Set([...document.querySelectorAll('[id]')].map(e=>e.id)).size === document.querySelectorAll('[id]').length"
    )
    capture("home")
    page.get_by_text("配菜单", exact=True).click()
    expect(page.locator(".recipe")).to_have_count(2)
    cards = page.locator(".recipe")
    before = cards.locator("h3").all_text_contents()
    capture("menu")
    cards.nth(1).get_by_text("做法与原文").click()
    expect(page.locator(".cited")).to_have_count(3)
    capture("evidence")
    close()
    cards.nth(1).get_by_text("换一道").click()
    expect(cards).to_have_count(4)
    after = cards.locator("h3").all_text_contents()[-2:]
    assert before[0] == after[0] and before[1] != after[1]
    page.get_by_text("撤销换菜").click()
    expect(cards).to_have_count(6)
    assert cards.locator("h3").all_text_contents()[-2:] == before
    cards.last.get_by_text("追问步骤").click()
    page.get_by_text("查看引用步骤").click()
    expect(page.locator("#body")).to_contain_text("番茄炒蛋")
    close()
    page.locator("header [data-action=trace]").click()
    expect(page.locator("#body")).to_contain_text("validate_menu")
    capture("trace")
    close()
    fresh()
    page.get_by_text("换食材", exact=True).click()
    expect(page.locator("#messages")).to_contain_text("姜拌黄瓜")
    page.get_by_text("对照原文").click()
    expect(page.locator("#body")).to_contain_text("蒜香拍黄瓜")
    close()
    fresh()
    ask("推荐两道菜")
    expect(page.locator(".answer").last).to_contain_text("还需确认")
    page.locator(".chip[data-action=pantry]").click()
    page.locator("#body input").fill("土豆、牛肉")
    page.get_by_text("加入当前库存").click()
    expect(cards).to_have_count(2)
    page.locator(".chip[data-action=profile]").click()
    page.locator("#body input").fill("花生, 鸡蛋")
    page.get_by_text("更新档案").click()
    expect(page.locator(".answer").last).to_contain_text("鸡蛋")
    ask("番茄炒蛋怎么做")
    expect(page.locator(".answer").last).to_contain_text("暂时没有合适的做法")
    sidebar()
    expect(page.locator("#history button")).to_have_count(3)
    page.locator("#history button").last.click()
    expect(cards).to_have_count(6)
    page.locator("#reset").click()
    page.get_by_text("确认重置").click()
    expect(page.locator("#home")).to_be_visible()

    # Lose a successful response after commit. Retrying must send the original body.
    requests = []
    ids = []

    def intercept(route):
        requests.append(route.request.post_data_json)
        response = route.fetch()
        ids.append(response.json()["trace_id"])
        if len(requests) == 1:
            route.abort("connectionreset")
        else:
            route.fulfill(response=response)

    page.route("**/chat", intercept)
    page.get_by_text("查菜谱", exact=True).click()
    page.locator("#notice button").click()
    expect(cards).to_have_count(1)
    assert requests[0] == requests[1] and ids[0] == ids[1]
    assert not errors, errors
    print(width, "menu / replace / undo / evidence / trace / edit / resume / memory / reset / replay OK")


def personal(page, url, token):
    page.goto(url, wait_until="networkidle")
    page.locator("#body input").fill("wrong-token")
    page.get_by_text("连接档案", exact=True).last.click()
    expect(page.locator("#body .error")).to_contain_text("访问令牌无效")
    expect(page.locator("#body input")).to_have_value("")
    page.locator("#body input").fill(token)
    page.get_by_text("连接档案", exact=True).last.click()
    expect(page.locator("#account")).to_have_text("个人模式")
    expect(page.locator("input[type=password]")).to_have_count(0)
    page.locator("#question").fill("我对鸡蛋过敏")
    page.locator("#question").press("Enter")
    expect(page.locator(".answer")).to_contain_text("鸡蛋")
    page.locator("[data-action=new]").click()
    page.locator(".chip[data-action=profile]").click()
    expect(page.locator("#body")).to_contain_text("长期 · 过敏")
    page.locator("dialog [data-action=close]").click()
    page.get_by_text("查菜谱", exact=True).click()
    expect(page.locator(".answer")).to_contain_text("暂时没有合适的做法")
    page.locator("[data-action=account]").click()
    page.get_by_text("退出账号", exact=True).click()
    expect(page.locator("#account")).to_have_text("连接档案")
    expect(page.locator("#history button")).to_have_count(0)
    assert page.evaluate("localStorage.length + sessionStorage.length") == 0
    page.locator("#body input").fill(token)
    page.get_by_text("连接档案", exact=True).last.click()
    expect(page.locator("#account")).to_have_text("个人模式")
    page.route("**/chat", lambda route: route.fulfill(status=401), times=1)
    page.locator("#question").fill("旧账号的请求")
    page.locator("#question").press("Enter")
    expect(page.locator("#account")).to_have_text("连接档案")
    expect(page.locator("#history button")).to_have_count(0)
    expect(page.locator("#body input")).to_have_value("")
    print("Personal profile / new session / sign out / revoked token OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chrome", help="Path to a local Chrome binary. Default is Playwright Chromium.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    with local_server() as url, sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome, headless=True)
        for w, h in ((1380, 890), (390, 844)):
            page = browser.new_page(
                viewport=dict(width=w, height=h), locale="zh-CN", has_touch=w < 600, is_mobile=w < 600
            )
            exercise(page, url, args.out)
            page.close()
        token = secrets.token_hex(24)
        with local_server(token) as private_url:
            personal(browser.new_page(), private_url, token)
        browser.close()


if __name__ == "__main__":
    main()
