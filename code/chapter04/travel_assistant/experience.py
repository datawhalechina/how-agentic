"""用同一旅行助手体验长文检索与对话记忆，并生成可回看的证据页面。"""
import argparse
import asyncio
import copy
from datetime import datetime
import html
import json
import os
from pathlib import Path
import shutil
import tomllib
import uuid

from dotenv import load_dotenv
from markdown_it import MarkdownIt
from context import Archive, ContextBuilder, TaskState
from harness import run_agent
from knowledge import documents, chunks
from memory import current, has_preference_history
from memory_review import MemoryReview, LABELS
from model_client import ChatCompletionsClient

ROOT = Path(__file__).resolve().parent
GUIDE = ROOT / "cases/long_guide"


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def evidence(path):
    """只统计实际工具结果，不把离线参考答案算进模型取得的证据。"""
    messages = json.loads((path / "messages.json").read_text(encoding="utf-8"))
    last_user = max(i for i, message in enumerate(messages) if message["role"] == "user")
    messages = messages[last_user:]
    calls = {call["id"]: call["function"]["name"] for message in messages
             for call in message.get("tool_calls") or []}
    result = []
    for message in messages:
        if message["role"] != "tool":
            continue
        name = calls.get(message["tool_call_id"])
        data = json.loads(message["content"])
        if name == "search_knowledge":
            result.extend({"action": "检索命中", **hit} for hit in data.get("hits", []))
        elif name == "read_source" and data.get("ok"):
            result.append({"action": "回读原文", **data})
    return result


def page(output, records, mode, corpus):
    escape = lambda value: html.escape(str(value))
    markdown = MarkdownIt("commonmark", {"html": False}).enable("table")
    panels = []
    for record in records:
        sections = []
        glance = ""
        reads = [item for item in record.get("evidence", []) if item["action"] == "回读原文"]
        if reads:
            read_chars = sum(len(item["text"]) for item in reads)
            glance = f"<p class='measure'>本轮回读 {len(reads)} 段原文，累计 {read_chars:,} 字符（含重复，不含检索片段）。</p>"
        for item in record.get("evidence", []):
            label = f"{item['action']} · {item['name']} · [{item.get('start', 0)}, {item.get('end', '')})"
            sections.append(f"<details><summary>{escape(label)}</summary><pre>{escape(item['text'])}</pre></details>")
        if mode == "memory":
            def value(item):
                if item is None:
                    return "尚未保存"
                content = item["value"]
                return "已撤回" if content is None else "、".join(content) if isinstance(content, list) else str(content)
            before, after = record.get("before", {}), record.get("after", record.get("before", {}))
            rows = []
            for field in sorted(before.keys() | after.keys()):
                rows.append(f"<tr><th>{escape(LABELS.get(field, field))}</th><td>{escape(value(before.get(field)))}</td><td>→</td><td>{escape(value(after.get(field)))}</td></tr>")
            glance += ("<div class='changes'><b>本轮记忆变化</b><table><thead><tr><th>偏好</th><th>保存前</th><th></th><th>保存后</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>") if rows else "<p class='measure'>当前范围尚无已保存的偏好。</p>"
            for key, title in [("before", "本轮之前的记忆"), ("candidates", "模型提取的候选与原话"),
                               ("accepted", "用户确认的写入"), ("after", "本轮之后的记忆")]:
                sections.append(f"<details><summary>{title}</summary><pre>{escape(json.dumps(record.get(key), ensure_ascii=False, indent=2))}</pre></details>")
        answer_label = "助手回复（随后由用户确认保存）" if record.get("accepted") else "助手回复"
        panels.append(f"<section><small>{escape(record['id'])} · {'新会话' if record.get('new_session') else '当前会话'}</small>"
                      f"<h2>{escape(record['question'])}</h2>{glance}<small>{answer_label}</small><div class='answer'>{markdown.render(record.get('answer', record.get('error', '')))}</div>"
                      + "".join(sections) + "</section>")
    comparison = ""
    if mode == "memory":
        # 只对照实际重复提出的问题；不根据预期结果生成推荐摘要。
        pairs = {}
        for record in records:
            if record.get("new_session") and record.get("answer") and not record.get("error"):
                pairs.setdefault(record["question"], []).append(record)
        pair = next((items for items in pairs.values() if len(items) >= 2), [])
        if pair:
            cards = []
            for record in (pair[0], pair[-1]):
                interest = record.get("before", {}).get("travel_interests", {}).get("value") or []
                cards.append(f"<article><h2>兴趣：{escape('、'.join(interest) or '未保存')}</h2><small>实际回答，可滚动阅读</small>"
                             f"<div class='answer compared'>{markdown.render(record['answer'])}</div></article>")
            comparison = f"<h2>同一个问题，要求改变以后</h2><p>{escape(pair[0]['question'])}</p><div class='comparison'>{''.join(cards)}</div>"
    body = ''.join(panels)
    if comparison:
        body = comparison + f"<details><summary>查看完整对话与依据（{len(records)} 轮）</summary>{body}</details>"
    title = "让回答有据可查" if mode == "rag" else "记忆怎样影响下一次建议"
    text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{title}</title><style>
body{{margin:0;background:#f4f5ef;color:#203d35;font-family:system-ui,'Microsoft YaHei',sans-serif;line-height:1.75}}
main{{max-width:1000px;margin:auto;padding:38px 24px}}h1{{font-size:32px}}h2{{font-size:21px;font-weight:600}}small{{color:#658076}}
section{{padding:28px;margin:24px 0;background:white;border:1px solid #dce4dc;border-radius:16px}}
.answer{{padding:18px;background:#f3f7f2;border-radius:10px;color:#263a33;overflow-wrap:anywhere;overflow-x:auto}}
.answer table{{border-collapse:collapse;font-size:14px}}.answer td,.answer th{{padding:8px;border:1px solid #dce4dc}}.answer img{{max-width:100%}}
.comparison{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}}.compared{{max-height:480px;overflow:auto}}@media(max-width:650px){{.comparison{{grid-template-columns:1fr}}}}
.measure{{color:#587164;font-size:14px}}.changes{{padding:14px 18px;margin:16px 0;border:1px solid #dce4dc;border-radius:10px;overflow-x:auto}}.changes table{{width:100%;text-align:left;font-size:14px}}.changes th,.changes td{{padding:8px}}
details{{border-top:1px solid #e5ebe4;margin-top:16px;padding-top:12px}}summary{{cursor:pointer;color:#315f50}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.7 ui-monospace,monospace}}a{{color:#315f50}}
</style><main><small>第 4 章 · 旅行助手</small><h1>{title}</h1>
<p>本次资料共 {corpus:,} 字符。以下是实际模型回答与工具结果，回答是否正确仍需结合原文核对。</p>
<p><a href="transcript.json">查看完整对照数据</a> · <a href="sources.json">资料来源与许可</a></p>
{body}<footer><p>指南原文及其整理内容来自维基导游杭州、苏州条目贡献者，按 <a href="https://creativecommons.org/licenses/by-sa/4.0/deed.zh-hans">CC BY-SA 4.0</a> 提供；固定版本和贡献历史见来源清单。该快照不代表实时运营信息。</p></footer></main></html>"""
    (output / "experience.html").write_text(text, encoding="utf-8")
    save(output / "transcript.json", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["rag", "memory"])
    parser.add_argument("--question", default="east_station", help="RAG 题目 ID，all 表示三题")
    parser.add_argument("--task", help="替换示例问题；记忆模式可配合 --once 在新进程中回忆")
    parser.add_argument("--replay", action="store_true", help="使用已公开的示例用户对话和确认选择；模型回复实时生成")
    parser.add_argument("--once", action="store_true", help="完成一轮，不自动确认记忆")
    parser.add_argument("--memory-path", type=Path)
    parser.add_argument("--user", default="reader")
    parser.add_argument("--trip", default="hangzhou")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--retrieval", choices=["lexical", "dense", "hybrid", "rerank"], default="lexical")
    parser.add_argument("--embedding-path")
    parser.add_argument("--reranker-path")
    args = parser.parse_args()
    if args.replay and (args.mode != "memory" or args.task or args.once):
        parser.error("--replay 用于完整记忆示例，不与 --task、--once 组合")
    if args.replay and args.memory_path and has_preference_history(args.memory_path, args.user, args.trip):
        parser.error("当前用户和行程已有记忆记录。回放会自动确认示例偏好，请省略 --memory-path 使用新库，"
                     "或用 --user、--trip 指定未使用过的范围。")
    load_dotenv(ROOT / ".env", override=False)
    required = ("BOOK_BASE_URL", "BOOK_API_KEY", "BOOK_MODEL")
    if any(not os.getenv(key) for key in required):
        parser.error("请先配置助手 .env 中的 BOOK_BASE_URL、BOOK_API_KEY、BOOK_MODEL")
    output = (args.output or ROOT / "runs" / (args.mode + "-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])).resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(GUIDE / "knowledge", output / "knowledge")
    shutil.copy2(GUIDE / "sources.json", output / "sources.json")
    config = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    config.update(knowledge_dir=output / "knowledge", memory_path=(args.memory_path or output / "preferences.sqlite").resolve())
    config["scope"] = {"user_id": args.user, "task_id": args.trip}
    config["plugins"] = {"mcp": False, "skill": False, "discovery": False, "knowledge": True, "memory": args.mode == "memory"}
    config["retrieval"].update(mode=args.retrieval, size=420, overlap=100)
    # 沿用配置中的预算：本轮多次回读与服务返回的推理字段也计入输入。
    for key in ("embedding_path", "reranker_path"):
        if getattr(args, key):
            config["retrieval"][key] = getattr(args, key)
    corpus = documents(config["knowledge_dir"])
    characters = sum(len(doc["text"]) for doc in corpus.values())
    print(f"资料：{len(corpus)} 篇，共 {characters:,} 字符，切为 {len(chunks(corpus, 420, 100))} 个片段。")
    print("证据页面：", output / "experience.html")
    print("记忆数据库：", config["memory_path"])
    client = ChatCompletionsClient(os.environ["BOOK_API_KEY"], os.environ["BOOK_BASE_URL"])
    if args.mode == "rag":
        questions = json.loads((GUIDE / "questions.json").read_text(encoding="utf-8"))
        steps = [{"id": q["id"], "message": q["question"], "new_session": True}
                 for q in questions if args.question in ("all", q["id"])]
        if args.task:
            steps = [{"id": "own_question", "message": args.task, "new_session": True}]
        if not steps:
            parser.error("未知题目 ID")
    elif args.replay:
        steps = json.loads((ROOT / "cases/preference_chat/dialogue.json").read_text(encoding="utf-8"))
        print("示例用户消息与确认选择来自 dialogue.json；所有模型提取和回答实时调用 API。")
    else:
        steps = []
        print("用自然语言聊天；/new 清空对话，/memory 查看偏好，/quit 退出。")
    records, messages = [], []
    builder = ContextBuilder(TaskState(), Archive(output / "archive"), **config["context"])
    number = 0
    while True:
        if args.mode == "rag" or args.replay:
            if number >= len(steps):
                break
            step = steps[number]
        else:
            try:
                user = args.task if number == 0 and args.task else input("你：").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if user == "/quit":
                break
            if user == "/new":
                messages.clear()
                builder.state.values.clear()
                print("已清空对话，保留已确认记忆。")
                continue
            if user == "/memory":
                print(json.dumps(current(config["memory_path"], **config["scope"], include_retracted=True), ensure_ascii=False, indent=2))
                continue
            if not user:
                continue
            step = {"message": user}
        number += 1
        if step.get("new_session"):
            messages.clear()
            builder.state.values.clear()
        record = {"id": step.get("id", f"turn-{number:02}"), "question": step["message"],
                  "new_session": not messages}
        path = output / record["id"]
        path.mkdir()
        before = current(config["memory_path"], **config["scope"], include_retracted=True) if args.mode == "memory" else {}
        review = MemoryReview(config["memory_path"], config["scope"], step["message"]) if args.mode == "memory" else None
        config["task"] = step["message"]
        print("\n你：", step["message"])
        record.update(before=before)
        try:
            answer = asyncio.run(run_agent(client, os.environ["BOOK_MODEL"], config, path, None, messages, builder, memory_review=review))
            (path / "answer.md").write_text(answer, encoding="utf-8")
            record.update(answer=answer, evidence=evidence(path))
            print(answer)
            accepted = []
            if review:
                record["candidates"] = copy.deepcopy(list(review.pending.values()))
                if args.replay:
                    expected = step["approve"]
                    actual = {key: value["value"] for key, value in review.pending.items()}
                    normalize = lambda value: sorted(value) if isinstance(value, list) else value
                    if {k: normalize(v) for k, v in actual.items()} != {k: normalize(v) for k, v in expected.items()}:
                        raise ValueError("模型提出的候选与示例用户愿意确认的内容不一致，未自动保存；请查看候选。")
                    accepted = [review.accept(field) for field in expected]
                    print("示例用户确认：", json.dumps(accepted, ensure_ascii=False))
                elif not args.once:
                    accepted = review.ask()
                record["accepted"] = accepted
                record["after"] = current(config["memory_path"], **config["scope"], include_retracted=True)
                if accepted:
                    messages.append({"role": "user", "content": "我已在确认入口保存：" + json.dumps(accepted, ensure_ascii=False)})
        except Exception as exc:
            record["error"] = type(exc).__name__ + "；本轮未完成，请检查调用轨迹和候选。"
            records.append(record)
            page(output, records, args.mode, characters)
            raise
        records.append(record)
        page(output, records, args.mode, characters)
        if args.once:
            break
    print("\n完成。打开：", output / "experience.html")


if __name__ == "__main__":
    main()
