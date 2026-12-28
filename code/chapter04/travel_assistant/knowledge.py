"""扫描本地 Markdown，按词项检索；返回可回查的原文位置和版本。"""
import copy
import hashlib
import json
from pathlib import Path
import re
from rank_bm25 import BM25Okapi

from registry import object_schema, TEXT


def terms(text):
    # 中文采用相邻双字，英文按词切分；查询和材料使用相同规则。
    result = re.findall(r"[a-z0-9]+", text.lower())
    for part in re.findall(r"[\u4e00-\u9fff]+", text):
        result.extend(part[i:i + 2] for i in range(len(part) - 1))
        if len(part) == 1:
            result.append(part)
    return result


def documents(directory):
    root = Path(directory).resolve()
    result = {}
    for path in sorted(root.glob("*.md")):
        if not path.resolve().is_relative_to(root):
            continue
        text = path.read_text(encoding="utf-8")
        result[path.name] = {"name": path.name, "text": text,
                             "version": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    return result


def chunks(docs, size=420, overlap=100):
    if not 0 <= overlap < size:
        raise ValueError("重叠量须小于片段长度")
    result = []
    for doc in docs.values():
        for start in range(0, len(doc["text"]), size - overlap):
            end = min(start + size, len(doc["text"]))
            result.append({"name": doc["name"], "version": doc["version"],
                           "start": start, "end": end, "text": doc["text"][start:end]})
            if end == len(doc["text"]):
                break
    return result


def rank_lexical(candidates, query):
    """由现成 BM25 组件评分，将结果与原来的来源记录对应。"""
    corpus = [terms(item["text"]) for item in candidates]
    query_terms = set(terms(query))
    if not query_terms or not any(corpus):
        return []
    scores = BM25Okapi(corpus).get_scores(list(query_terms))
    # 无共同词项的片段不进入词项候选；分数本身不是相关概率。
    scored = [{**item, "score": float(score)}
              for item, words, score in zip(candidates, corpus, scores)
              if query_terms.intersection(words)]
    return sorted(scored, key=lambda item: -item["score"])


def search(directory, query, limit=3, size=420, overlap=100, ranker=None):
    if not query.strip() or not 1 <= limit <= 10:
        raise ValueError("查询不能为空，候选数量为 1 到 10")
    candidates = chunks(documents(directory), size, overlap)
    # 默认只用词项检索；加入其他排序器不改变工具协议。
    ranking = (ranker or rank_lexical)(candidates, query)
    return ranking[:limit]


def read_source(directory, name, version, start=0, end=None):
    doc = documents(directory).get(name)
    if doc is None:
        return {"ok": False, "error": "source_not_found"}
    if doc["version"] != version:
        return {"ok": False, "error": "source_changed", "hint": "资料已更新，请重新检索。"}
    length = len(doc["text"])
    if end is None:
        end = min(start + 2000, length)
    if (type(start) is not int or type(end) is not int
            or not 0 <= start < end <= length or end - start > 2000):
        return {"ok": False, "error": "invalid_range", "length": length,
                "hint": "按检索命中的字符位置回读，每次最多 2000 字符；end 不包含在范围内。"}
    return {"ok": True, **doc, "text": doc["text"][start:end],
            "start": start, "end": end, "length": length, "partial": start > 0 or end < length}


def refresh_evidence(messages, directory):
    """在提交新输入前移除已失效的工具证据，完整历史保持原样。"""
    view = copy.deepcopy(messages)
    latest = documents(directory)
    calls = {}
    for message in view:
        for call in message.get("tool_calls") or []:
            calls[call["id"]] = call["function"]["name"]
        if message["role"] != "tool":
            continue
        tool = calls.get(message.get("tool_call_id"))
        if tool not in {"search_knowledge", "read_source", "read_archive"}:
            continue
        try:
            evidence = json.loads(message["content"])
            # 长的归档回读结果也会再次归档。只展开 Archive.read 的成功回包，
            # 不把 read_source 等工具的 text 正文继续当作工具结果解析。
            while (tool == "read_archive" and isinstance(evidence, dict)
                   and evidence.get("ok") is True and evidence.keys() == {"ok", "key", "text"}):
                evidence = json.loads(evidence["text"])
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(evidence, dict):
            continue
        items = evidence.get("hits", [evidence])
        stale = [item["name"] for item in items if isinstance(item, dict)
                 and "name" in item and "version" in item
                 and latest.get(item["name"], {}).get("version") != item["version"]]
        if stale:
            message["content"] = json.dumps({
                "ok": False, "error": "source_changed", "sources": sorted(set(stale)),
                "hint": "这些资料已更新或删除，请重新检索并回读；旧结果不再作为当前依据。",
            }, ensure_ascii=False)
    return view


def register_knowledge(registry, directory, size=420, overlap=100, ranker=None):
    def retrieve(query):
        return {"ok": True, "query": query,
                "hits": search(directory, query, size=size, overlap=overlap, ranker=ranker)}

    registry.add("search_knowledge", "检索本地资料，返回候选片段、文件名、版本和位置。",
                 object_schema(query={**TEXT, "maxLength": 200}), retrieve)
    schema = object_schema(name=TEXT, version=TEXT)
    schema["properties"].update(start={"type": "integer", "minimum": 0},
                                end={"type": "integer", "minimum": 1})
    registry.add("read_source", "按文件名、版本和字符位置回读原文。短文可省略位置；长文应围绕命中 start/end 扩展上下文，每次最多 2000 字符。partial 表示尚未读完整篇；版本变化须重新检索。",
                 schema, lambda name, version, start=0, end=None:
                 read_source(directory, name, version, start, end))
