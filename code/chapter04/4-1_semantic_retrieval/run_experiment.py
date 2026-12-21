"""同一批真实资料、同一组问题，比较检索结果并回读原文。"""
import argparse
from datetime import datetime
from html import escape
import json
from pathlib import Path
import shutil
import sys
import uuid

HERE = Path(__file__).resolve().parent
APP = HERE.parent / "travel_assistant"
sys.path.insert(0, str(APP))
from knowledge import documents, chunks, search, read_source
from retrieval import make_ranker, EMBEDDING, RERANKER

LABELS = {"lexical": "关键词 · BM25", "dense": "语义 · Embedding",
          "hybrid": "融合 · RRF", "rerank": "重排 · Reranker"}


def read_context(directory, hit, length):
    """回读完整命中片段及前后各至多 250 个字符。"""
    start = max(0, hit["start"] - 250)
    end = min(length, hit["end"] + 250)
    limit = 2000  # read_source 每次最多读取 2000 个字符。
    parts = []
    for offset in range(start, end, limit):
        part = read_source(directory, hit["name"], hit["version"], offset, min(offset + limit, end))
        if not part["ok"]:
            raise ValueError("来源回读失败")
        parts.append(part)
    return {**parts[0], "end": end, "text": "".join(part["text"] for part in parts),
            "partial": start > 0 or end < length}


def render(output, records, modes, corpus, size, overlap):
    sections = []
    for record in records:
        columns = []
        for mode in modes:
            cards = []
            for number, hit in enumerate(record["rankings"][mode], 1):
                source = hit["source"]
                left, right = hit["start"] - source["start"], hit["end"] - source["start"]
                text = source["text"]
                context = escape(text[:left]) + '<mark>' + escape(text[left:right]) + '</mark>' + escape(text[right:])
                preview = hit["text"][:180] + ('…' if len(hit["text"]) > 180 else '')
                cards.append(f'<article><small>#{number} · {escape(hit["name"])} · 片段预览</small>'
                             f'<p>{escape(preview)}</p><details><summary>完整片段与附近原文</summary><small>字符 [{hit["start"]}, {hit["end"]})</small><pre>{context}</pre></details></article>')
            columns.append(f'<div class="column"><h3>{LABELS[mode]}</h3>{"".join(cards) or "<p>没有匹配片段</p>"}</div>')
        sections.append(f'<section><small>{escape(record["title"])}</small><h2>{escape(record["query"])}</h2>'
                        f'<p class="hint">{escape(record["observe"])}</p><div class="columns">{"".join(columns)}</div></section>')
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>不同说法能否找到同一份资料</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f5ef;color:#203d35;font:16px/1.8 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1280px;margin:auto;padding:40px 24px}h1{font-size:32px}h2{font-size:22px}h3{font-size:17px;margin:0 0 14px}
section{margin:36px 0}.hint,small{color:#60796b}.columns{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:18px}
article{padding:18px;margin:12px 0;background:white;border:1px solid #dce4dc;border-radius:12px;overflow-wrap:anywhere}
article p{font-size:15px;white-space:pre-wrap}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.8 system-ui}
summary,a{color:#315f50}summary{cursor:pointer}mark{background:#fff0bd;color:inherit}footer{font-size:14px;border-top:1px solid #dce4dc;padding-top:18px}
@media(max-width:600px){main{padding:22px 16px}.columns{grid-template-columns:1fr}h1{font-size:27px}}
</style><main><small>实验 4-1 · 真实检索结果</small><h1>换个说法，还能找到吗？</h1>'''
    html += f'<p>{len(corpus)} 篇资料 · {sum(len(x["text"]) for x in corpus.values()):,} 字符 · 每段 {size} 字符，重叠 {overlap} 字符。</p>'
    html += '<p>先对照原文是否有用，再看排名变化。两种说法成组排列；每个片段都可展开回读。</p>' + ''.join(sections)
    html += '<footer><a href="result.json">查看数值与完整数据</a> · <a href="sources.json">资料来源</a><p>默认指南来自维基导游杭州、苏州条目贡献者，原文及整理内容按 CC BY-SA 4.0 提供。固定快照不代表当前运营信息。</p></footer></main></html>'
    (output / "experience.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=list(LABELS), default=["lexical", "dense"])
    parser.add_argument("--query")
    parser.add_argument("--case", choices=["tea", "history", "station", "all"], default="tea")
    parser.add_argument("--size", type=int, default=420)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--embedding-path")
    parser.add_argument("--reranker-path")
    parser.add_argument("--knowledge", type=Path, default=APP / "cases/long_guide/knowledge")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    corpus = documents(args.knowledge)
    if not corpus:
        parser.error("资料目录中没有 Markdown 文件")
    chunks(corpus, args.size, args.overlap)  # 先校验切分参数，再加载权重。
    output = (args.output or HERE / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S") + '-' + uuid.uuid4().hex[:6])).resolve()
    output.mkdir(parents=True, exist_ok=False)
    # 保存本次输入，使原文变化以后仍能核对本次结果。
    (output / "knowledge").mkdir()
    for name, doc in corpus.items():
        (output / "knowledge" / name).write_text(doc["text"], encoding="utf-8")
    source = args.knowledge.parent / 'sources.json'
    if source.is_file():
        shutil.copy2(source, output / 'sources.json')
    else:
        (output / 'sources.json').write_text(json.dumps({"source":"用户提供的 Markdown 资料", "files":list(corpus)}, ensure_ascii=False, indent=2), encoding='utf-8')
    cases = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))
    cases = [case for case in cases if args.case in ("all", case["id"])]
    if args.query:
        cases = [{"title":"自己的问题", "queries":[args.query], "observe":"核对返回原文能否支持你的问题，留意对象和条件。"}]
    records = [{"title":case["title"],"query":query,"observe":case["observe"],"rankings":{}}
               for case in cases for query in case["queries"]]
    for mode in dict.fromkeys(args.modes):
        print(f"计算 {LABELS[mode]}……", flush=True)
        ranker = make_ranker({"mode":mode, "embedding_path":args.embedding_path,
                              "reranker_path":args.reranker_path, "window":10})
        for record in records:
            hits = search(output / "knowledge", record["query"], size=args.size, overlap=args.overlap, ranker=ranker)
            for hit in hits:
                hit["source"] = read_context(output / "knowledge", hit, len(corpus[hit["name"]]["text"]))
            record["rankings"][mode] = hits
        del ranker
    result = {"size":args.size,"overlap":args.overlap,"models":{"embedding":EMBEDDING,"reranker":RERANKER},"records":records}
    (output / "result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2), encoding="utf-8")
    render(output, records, list(dict.fromkeys(args.modes)), corpus, args.size, args.overlap)
    print("打开：", output / "experience.html")


if __name__ == "__main__":
    main()
