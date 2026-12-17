"use strict";

// Dialogue state lives on the server. Only this tab holds the transcript and optional token.
const $ = selector => document.querySelector(selector);
const dialog = $("dialog"), panel = $("#body"), question = $("#question");
const svgNS = "http://www.w3.org/2000/svg";
let capabilities, token = "", busy = false, current, historyList = [], panelVersion = 0;

function node(name, text, className) {
  const e = document.createElement(name);
  if (text != null) e.textContent = text;
  if (className) e.className = className;
  return e;
}

function icon(id) {
  const svg = document.createElementNS(svgNS, "svg");
  const use = document.createElementNS(svgNS, "use");
  use.setAttribute("href", "#i-" + id);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

function button(label, fn, symbol, cls = "minor") {
  const e = node("button", label, cls);
  e.type = "button";
  if (symbol) e.prepend(icon(symbol));
  e.onclick = fn;
  return e;
}

async function request(path, payload, authorization = token) {
  const abort = new AbortController();
  const timer = setTimeout(() => abort.abort(), 35000);
  try {
    const response = await fetch("/" + path, {
      method: payload ? "POST" : "GET",
      headers: {"Content-Type":"application/json", ...(authorization ? {Authorization:"Bearer " + authorization} : {})},
      body: payload ? JSON.stringify(payload) : undefined,
      signal: abort.signal, cache: "no-store"
    });
    if (!response.ok) {
      const error = new Error(({
        401:"访问令牌无效，请重新连接。",
        404:"这条引用已过期，请重新查询。",
        409:path === "evidence" ? "档案、日期或限制已变更，无法展示原文。请重新查询。" :
          "会话或档案已更新。请新建对话后重新确认需求。",
        422:"请检查输入格式和长度。",
        503:"服务繁忙，请稍后重试。"
      })[response.status] || "服务暂时不可用，请稍后重试。");
      error.status = response.status;
      throw error;
    }
    return await response.json();
  } catch (error) {
    if (error.status) throw error;
    throw new Error(abort.signal.aborted ? "等待超时，可安全重试本次请求。" : "连接中断，请检查服务后重试。");
  } finally {
    clearTimeout(timer);
  }
}

function show(title) {
  panelVersion++;
  $("#title").textContent = title;
  panel.replaceChildren();
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
  return panelVersion;
}

function row(label, value) {
  const e = node("div", null, "stat");
  e.append(node("span",label), node("b",value));
  return e;
}

function tags(values) {
  const e = node("div");
  for (const v of values) e.append(node("span", v, "tag"));
  return e;
}

function steps(values, cited) {
  const list = node("ol", null, "steps");
  values.forEach((v,i) => list.append(node("li",v,cited.includes(i+1) ? "cited" : "")));
  return list;
}

function notice(message, retry) {
  const box = $("#notice");
  box.replaceChildren();
  box.hidden = !message;
  box.className = busy ? "loading" : "";
  if (message) box.append(node("span", message));
  if (retry) box.append(button("重试", retry));
}

function fresh() {
  if (busy) return;
  selectSession({id:crypto.randomUUID(), turns:[], version:0, context:{}, draft:""});
}

function selectSession(s) {
  if (busy) return;
  document.body.classList.remove("opened");
  if (current) current.draft = question.value;
  current = s;
  question.value = current.draft;
  resize();
  draw();
  if (!current.closed) notice(current.error, current.failed ? retry : null);
}

function draw() {
  const turns = current.turns, hasTurns = !!turns.length;
  $("#home").hidden = hasTurns || !!current.pending;
  ($("#home").hidden ? $("#dock") : $("#start")).append($("#composer"));
  $("#topic").textContent = current.title || "新对话";
  const {pantry = [],taboos = [],people,exceptions = {}} = current.context;
  $("#stock").textContent = pantry.length || "";
  const context = $("#context");
  context.replaceChildren();
  context.hidden = !hasTurns || (!pantry.length && !taboos.length && !people);
  if (pantry.length) context.append(button(pantry.join("、"),actions.pantry,"basket","textbtn"));
  if (taboos.length) context.append(button("忌口 · "+taboos.join("、") +
    (Object.keys(exceptions).length ? "（含本餐例外）" : ""),actions.profile,"leaf","textbtn"));
  if (people) context.append(button(people + " 人",actions.profile,"profile","textbtn"));
  $("#reset").hidden = !hasTurns && !current.pending;
  $("#history").replaceChildren();
  if (!historyList.length) $("#history").append(node("p", "还没有对话"));
  for (const s of historyList) {
    const entry = button("", () => selectSession(s), "chat", s === current ? "active" : "");
    entry.append(node("span", s.title));
    $("#history").append(entry);
  }
  const messages = $("#messages");
  messages.replaceChildren();
  const lastMenu = turns.filter(x => x.response.menu.length).at(-1);
  for (const t of turns) {
    messages.append(node("div",t.text,"user"));
    messages.append(answer(t.response,t === lastMenu,t === turns.at(-1)));
  }
  if (current.pending) messages.append(node("div",current.pending.text,"user"));
  question.disabled = busy || current.closed || !!current.pending;
  $("#send").disabled = question.disabled;
  $("#reset").disabled = busy;
  if (current.closed) {
    notice(current.error || "这段对话已结束。",fresh);
    $("#notice button").textContent = "新对话";
  }
  const scroller = $("#scroll");
  scroller.scrollTop = scroller.scrollHeight;
}

function resize() {
  question.style.height = "";
  if (question.value) question.style.height = Math.min(150,question.scrollHeight + 3) + "px";
}

function retry() {
  if (current.pending) submit(current.pending.text, true);
}

async function submit(text, replay = false) {
  text = text.trim();
  if (busy || !text || current.closed || (current.pending && !replay)) return;
  if (!capabilities) return connect();
  if (capabilities.personal && !token) return account();
  dialog.close();
  document.body.classList.remove("opened");
  current.pending ||= {text, session_id:current.id, request_id:crypto.randomUUID(),
                      expected_version:current.version, render:false};
  if (!current.title) {
    current.title = text.slice(0,32);
    historyList.unshift(current);
  }
  question.value = "";
  resize();
  busy = true;
  draw();
  notice("正在处理你的请求…");
  try {
    const started = performance.now();
    const response = await request("chat",current.pending);
    response.browserMs = Math.round(performance.now() - started);
    current.turns.push({text,response});
    current.version = response.state_version;
    current.context = response.context;
    current.closed = response.closed;
    current.pending = current.error = current.failed = null;
    notice();
  } catch (error) {
    current.error = error.message;
    current.failed = ![409,422,401].includes(error.status);
    if (error.status === 409 || error.status === 422) {
      question.value = text;
      current.pending = null;
      if (error.status === 409) current.closed = true;
    }
    if (error.status === 401) {
      busy = false;
      disconnect();
      return;
    }
    notice(error.message,current.failed ? retry : fresh);
    if (!current.failed) $("#notice button").textContent = "新对话";
    $("#notice").className = "";
  } finally {
    busy = false;
    draw();
    if (!question.disabled && innerWidth > 700) question.focus();
  }
}

async function evidence(response, id) {
  const version = show("菜谱原文");
  panel.append(node("p","正在回查原菜谱…"));
  try {
    const source = await request("evidence",{session_id:current.id,trace_id:response.trace_id,recipe_id:id});
    if (version !== panelVersion) return;
    panel.replaceChildren(node("h3",source.name),
      node("small","菜谱 #" + id + " · " + source.index_version.slice(0,12)),
      node("h3","原始配料"),tags(source.ingredients),node("h3","烹饪步骤"),
      node("p",source.kind === "original_before_edit" ? "高亮处是改做前的原始步骤。" : "高亮处是本次回答引用的步骤。"),
      steps(source.steps,source.step_ids));
  } catch (error) {
    if (version === panelVersion) panel.replaceChildren(node("p",error.message,"error"));
  }
}

function recipe(r,dish,active) {
  const invalid = current.context.invalid_ids?.includes(dish.recipe_id);
  const card = node("section",null,"recipe" + (invalid ? " invalid" : ""));
  const title = node("h3",dish.position + ". " + dish.name);
  card.append(title);
  if (active && !current.closed) {
    const change = r.trace.intent === "how_to" && !current.context.pantry.length ?
      "换一个" : "第" + "一二三四"[dish.position-1] + "道换一个";
    title.append(button("换一道", () => submit(change), "swap"));
  }
  if (invalid) {
    card.append(node("p","已不符合当前限制，请换一道。","caution"));
    return card;
  }
  if (dish.matched.length) card.append(node("p","已有　" + dish.matched.join("、"),"matched"));
  if (dish.missing.length) card.append(node("p",(dish.matched.length?"还需　":"用料　")+dish.missing.join("、"),
    dish.matched.length?"missing":""));
  const controls = node("div",null,"row");
  controls.append(button("做法与原文",()=>evidence(r,dish.recipe_id),"book"));
  if (active && !current.closed) {
    controls.append(button("追问步骤",()=>submit("第"+"一二三四"[dish.position-1]+"道怎么做？")));
  }
  card.append(controls);
  return card;
}

function answer(r,active,last) {
  const box = node("article",null,"answer"), mark = node("span",null,"mark");
  mark.append(icon("bowl"));
  const body = node("div",null,"content");
  box.append(mark,body);
  if (r.menu.length) {
    const headline = r.trace.intent === "undo" ? "已恢复上次菜单" :
      r.trace.intent === "replace" ? "已更新菜单" : r.menu.length===1 ? "找到这份做法" : "为你搭配了 " + r.menu.length + " 道菜";
    body.append(node("h3",headline));
    r.menu.forEach(d => body.append(recipe(r,d,active)));
    if (active && current.context.can_undo && !current.closed)
      body.append(button("撤销换菜",()=>submit("撤销"),"undo"));
  } else if (r.adaptation) {
    const a = r.adaptation;
    body.append(node("h3","改做建议 · " + a.name),
      node("p",a.added ? "把"+a.removed+"换成"+a.added : "去掉"+a.removed),
      tags(a.ingredients),node("small","高亮为改动步骤，原始菜谱保持不变。"),
      steps(a.steps,a.changed_steps),button("对照原文",()=>evidence(r,a.source_id),"book"));
  } else {
    const label = {clarify:"还需确认",no_solution:"暂时没有合适的做法",error:"这次没有完成"}[r.status];
    if (label) body.append(node("h3",label,"caution"));
    body.append(node("p",r.raw));
    r.evidence.forEach(e => body.append(button("查看引用步骤",()=>evidence(r,e.recipe_id),"book")));
    if (last && r.status==="error")
      body.append(button("重新执行",()=>submit(current.turns.at(-1).text)));
  }
  if (last && r.warnings.includes("previous_menu_invalid"))
    body.append(node("p","之前的菜单已不符合当前限制，请重新选择。","caution"));
  if (r.warnings.some(x=>x.startsWith("generator_")))
    body.append(node("small","模型未能确认操作，已按规则处理。"));
  const actions = node("div",null,"row");
  actions.append(button("执行轨迹 · "+Math.round(r.trace.ms)+" ms",()=>trace(r),"trace","textbtn"));
  body.append(actions);
  return box;
}

function trace(r = current.turns.at(-1)?.response) {
  show("执行轨迹");
  if (!r) return panel.append(node("p","发送消息后，可以在这里查看任务路由、工具结果和耗时。"));
  const t = r.trace, m = t.model;
  panel.append(node("small","本轮追踪 ID · "+r.trace_id),row("任务",t.intent || "未分类"),
    row("状态",t.status),row("浏览器往返",r.browserMs+" ms"),row("会话排队",t.wait_ms+" ms"),row("处理耗时",t.ms+" ms"));
  if (t.cause) panel.append(row("未完成原因",t.cause));
  if (t.skills.length) {
    panel.append(node("h3","已使用的技能"));
    t.skills.forEach(s => panel.append(row(s.name,"v"+s.version)));
  }
  if (r.planning) panel.append(row("规划算法",r.planning.method));
  panel.append(node("h3","工具调用"),node("small",t.tool_successes+" / "+t.tool_calls+" 次成功"));
  t.tools.forEach((x,i)=>panel.append(row((i+1)+". "+x.tool,x.outcome+" · "+x.ms+" ms")));
  for (const [key,value] of Object.entries(t.filtered)) panel.append(row("过滤 · "+key,value+" 条"));
  panel.append(node("h3","模型决策"));
  if (!m.calls) panel.append(node("p","本轮由规则处理，未调用模型。"));
  for (const d of t.decisions)
    panel.append(row(d.action || d.stage,d.outcome+" · "+d.ms+" ms"));
  if (m.calls) panel.append(row("输入 / 输出 Token",m.input_tokens+" / "+m.output_tokens),
    row("预估费用",t.estimated_usd==null ? (t.usage_complete?"未配置单价":"用量不完整"):"$"+t.estimated_usd));
  if (r.warnings.length) panel.append(node("h3","执行提示"),tags(r.warnings));
  panel.append(node("h3","版本"),row("索引",t.index_version.slice(0,12)),row("知识库",t.knowledge_version.slice(0,12)));
}

function field(title,placeholder,type="text") {
  const label = node("label",title);
  const input = node("input");
  input.type = type;
  input.required = true;
  input.placeholder = placeholder;
  input.autocomplete = "off";
  input.maxLength = type==="password" ? 1024 : 96;
  label.append(input);
  return {input,label};
}

function form(action,fields,fn) {
  const f = node("form"), save = node("button",action,"primary");
  f.append(...fields,save);
  f.onsubmit = async event => {
    event.preventDefault();
    save.disabled = true;
    try { await fn(); } finally { save.disabled = false; }
  };
  panel.append(f);
}

function pantry() {
  if (busy || current.closed || current.pending) return;
  show("我的食材");
  const list = current.context.pantry || [];
  panel.append(node("p",list.length ? "点选已用完的食材，将它移出本次库存。" : "当前对话还没有记录食材。"));
  const chips = node("div",null,"row");
  list.forEach(food => chips.append(button(food+" · 用完了",()=>submit(food+"用完了"),"close")));
  panel.append(chips);
  const {label,input} = field("添加食材","如 黄瓜、番茄、鸡蛋");
  form("加入当前库存",[label],()=>submit("家里有"+input.value.trim()));
  if (list.length) panel.append(button("按库存推荐两道菜",()=>submit("推荐两道菜"),"basket","textbtn"));
  input.focus();
}

async function profile() {
  if (busy || current.closed || current.pending) return;
  const version = show("饮食档案");
  panel.append(node("p","正在读取当前档案…"));
  try {
    const view = await request("profile",{session_id:current.id});
    if (version!==panelVersion) return;
    const categories = {avoid:"忌口",like:"喜欢",dislike:"不喜欢",allergy:"过敏",allow:"允许",exception:"例外"};
    panel.replaceChildren(node("p",capabilities.personal ? "长期记录在同一账号的对话中共享。":"访客记录仅用于当前对话。"),
      row("用餐人数",view.context.people || "未设置"),row("当前忌口",view.context.taboos.join("、") || "未记录"));
    for (const fact of view.facts) {
      const desc = fact.starts_on || (fact.scope==="meal" ? "本餐" : capabilities.personal?"长期":"本次对话");
      panel.append(row(desc + " · " + (fact.subject==="guest"?"同行者":"") + categories[fact.category],fact.entity));
    }
    const selection = node("select");
    selection.setAttribute("aria-label","记录类型");
    const types = [["忌口","我不吃"],["过敏","我对","过敏"],["喜欢","我喜欢"],["不喜欢","我不喜欢"],
      ["仅本餐不吃","这顿不吃"],["取消忌口","取消","忌口"],["忘记偏好","忘记","的偏好"],["用餐人数","","个人吃"]];
    types.forEach(([name],i)=>selection.add(new Option(name,i)));
    const {label,input} = field("食材或人数","如 花生");
    form("更新档案",[selection,label],()=>{
      const [,prefix,suffix] = types[selection.value];
      const value = input.value.trim().replace(/\s*[,，、]\s*/g,"、");
      const items = value.split("、");
      const people = selection.value === "7";
      if (people ? !/^(?:[1-9]\d?|[一二两三四五六七八九])$/.test(value) :
          (items.some(item=>!item || item.length>16) || (Number(selection.value)>4 && items.length>1))) {
        input.setCustomValidity(people ? "请输入 1 到 99 的人数" : "每项食材限 16 字，取消和忘记请逐项操作");
        input.oninput = ()=>input.setCustomValidity("");
        input.reportValidity();
        return;
      }
      return submit(prefix+value+(suffix||""));
    });
    if (view.facts.length || view.feedback_count)
      panel.append(button("申请清空个人记忆",()=>submit("清空个人记忆"),"reset","textbtn"));
  } catch (error) {
    if (version===panelVersion) panel.replaceChildren(node("p",error.message,"error"),button("重新连接",account));
  }
}

function disconnect() {
  // Never replay an old account's pending request after a new sign-in.
  token = "";
  historyList = [];
  fresh();
  $("#account").textContent = "连接档案";
  $("#scope").textContent = "需要访问令牌";
  account();
}

function account() {
  if (dialog.open) dialog.close();
  const version = show("使用模式");
  if (!capabilities?.personal) {
    panel.append(node("h3","本地访客"),node("p","每段对话的库存与档案独立。刷新后浏览器会清除对话列表，服务端闲置一小时后回收会话。"),
      node("p","跨会话记忆需要在服务端启用个人模式。"));
    return;
  }
  if (token) {
    panel.append(node("p","已连接个人档案。退出会清除本页的令牌与对话记录。"),
      button("退出账号",disconnect,"lock"));
    return;
  }
  panel.append(node("p","请输入服务端配置的个人访问令牌。令牌仅保留在当前页面内存中。"));
  const {label,input} = field("访问令牌","个人令牌","password");
  const status = node("p",null,"error");
  form("连接档案",[label,status],async()=>{
    const candidate = input.value.trim();
    input.value = "";
    if (!candidate) return;
    try {
      await request("profile",{session_id:current.id},candidate);
      if (!dialog.open || version !== panelVersion) return;
      token = candidate;
      dialog.close();
      $("#account").textContent = "个人模式";
      $("#scope").textContent = "跨对话记忆已开启";
    } catch (error) {
      if (version === panelVersion) status.textContent = error.message;
    }
  });
}

function reset() {
  if (busy) return;
  show("重置对话");
  panel.append(node("p","将删除本段对话、菜单与库存。个人模式下的长期档案会保留。"),
    button("确认重置",async()=>{
      if (busy) return;
      busy = true;
      try {
        await request("reset",{session_id:current.id});
        historyList = historyList.filter(s=>s!==current);
        dialog.close();
        busy = false;
        fresh();
      } catch (error) { panel.append(node("p",error.message,"error")); }
      finally { busy = false; }
    },"reset","primary danger"));
}

async function connect() {
  try {
    capabilities = await request("capabilities");
    const demo = capabilities.mode==="fts";
    $("#mode").textContent = (demo?"示例库":"本地索引") + " · " +
        ({mlx:"本地模型",rules:"规则模式",legacy:"外部模型"})[capabilities.engine];
    $("#origin").textContent = demo ? "自写示例库" : "本地索引";
    if (!demo) {
      const third = $(".cards button:last-child");
      third.dataset.prompt = capabilities.adaptation ? "凉拌黄瓜，把香醋换成米醋" : "拍黄瓜怎么做";
      third.querySelector("strong").textContent = capabilities.adaptation ? "换食材" : "学凉菜";
      third.querySelector("span").textContent = capabilities.adaptation ? "香醋能换成米醋吗？" : "试试家常拍黄瓜";
    }
    notice();
    if (capabilities.personal && !token) {
      $("#account").textContent = "连接档案";
      $("#scope").textContent = "需要访问令牌";
      account();
    }
  } catch(error) { notice(error.message,connect); }
}

const actions = {
  new:fresh,pantry,profile,account,reset,trace:()=>trace(),close:()=>dialog.close(),
  toggle:()=>document.body.classList.toggle(innerWidth>900 ? "folded" : "opened")
};
document.querySelectorAll("[data-action]").forEach(el=>el.onclick=()=>{
  if (el.dataset.action!=="toggle") document.body.classList.remove("opened");
  if (busy && !["toggle","trace","close"].includes(el.dataset.action)) return;
  if ((current.pending || current.closed) && ["profile","pantry"].includes(el.dataset.action)) return;
  actions[el.dataset.action]();
});
document.querySelectorAll("[data-prompt]").forEach(el=>el.onclick=()=>submit(el.dataset.prompt));
$("#shade").onclick=()=>document.body.classList.remove("opened");
document.addEventListener("keydown",e=>{ if (e.key==="Escape") document.body.classList.remove("opened"); });
dialog.addEventListener("close",()=>{
  if (!dialog.open) {
    panelVersion++;
    panel.replaceChildren();
  }
});
dialog.onclick = event => {if (event.target===dialog && event.clientX<dialog.getBoundingClientRect().left) dialog.close();};
question.oninput = resize;
question.onkeydown = e => {
  if (e.key==="Enter" && !e.shiftKey && !e.isComposing && e.keyCode!==229) {
    e.preventDefault();
    $("#ask").requestSubmit();
  }
};
$("#ask").onsubmit = event => {event.preventDefault(); submit(question.value);};
fresh();
connect();
