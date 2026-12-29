"""将实际回答和文件并排呈现；原始交互可展开查看。"""
import html
from itertools import combinations
import json
import os

import markdown


def valid_result_path(output):
    """在写入前确认 JSON、行程和结果页使用独立的文件。"""
    names = ("itinerary.md", "experience.html")
    # Windows 打开文件时会忽略名称末尾的点和空格。
    if not output.name or output.name.rstrip(" .").lower() in names:
        return False
    if os.name == "nt":
        reserved = os.path.isreserved(output) if hasattr(os.path, "isreserved") else output.is_reserved()
        if reserved or ":" in output.name:
            return False

    paths = [output, *(output.parent / name for name in names)]
    if any(path.is_dir() for path in paths):
        return False
    for first, second in combinations(paths, 2):
        # resolve 也能检查尚未写出的目标，samefile 还能识别已有文件的硬链接。
        if first.resolve() == second.resolve():
            return False
        if first.exists() and second.exists() and first.samefile(second):
            return False
    return True


def write_report(output, title, panels):
    def esc(value): return html.escape(str(value))
    cards = []
    for item in panels:
        details = esc(json.dumps(item.get("details", {}), ensure_ascii=False, indent=2))
        cards.append(f'<section><h2>{esc(item["title"])}</h2><p>{esc(item.get("note", ""))}</p>'
                     f'<div class="document">{markdown.markdown(esc(item.get("text", "")), extensions=["tables", "fenced_code"])}</div><details><summary>查看实际输入与依据</summary>'
                     f'<pre>{details}</pre></details></section>')
    page = '<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src &apos;none&apos;; style-src &apos;unsafe-inline&apos;"><meta name="viewport" content="width=device-width,initial-scale=1">'
    page += f'<title>{esc(title)}</title><style>body{{margin:0;background:#f5f6f1;color:#18352e;font:17px/1.75 system-ui}}main{{max-width:1160px;margin:48px auto;padding:0 24px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:24px}}section{{background:white;border:1px solid #d5dfd5;border-radius:18px;padding:26px;min-width:0}}h1{{font-size:30px}}h2{{font-size:22px}}pre{{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere;max-height:580px;overflow:auto}}details pre{{font-size:13px}}.document{{max-height:580px;overflow:auto;font-size:16px}}.document h1{{font-size:20px}}.document h2{{font-size:18px}}.document table{{font-size:13px;border-collapse:collapse;display:block;overflow:auto}}td,th{{border:1px solid #d5dfd5;padding:8px}}.document p{{color:inherit}}summary{{cursor:pointer;color:#39765f}}p{{color:#61756e}}</style>'
    page += f'<main><h1>{esc(title)}</h1><p>下面呈现本次实际运行的结果。展开各项可查看交互和依据。</p><div class="grid">'+''.join(cards)+'</div></main></html>'
    (output / "experience.html").write_text(page, encoding="utf-8")


def error_kind(exc):
    """只记录异常类型，不输出可能带凭据的第三方异常原文。"""
    children = getattr(exc, "exceptions", ())
    return ", ".join(error_kind(child) for child in children) if children else type(exc).__name__
