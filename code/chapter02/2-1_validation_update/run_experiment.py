"""用助手的真实工具检查格式错误、过期写入与重新读取后的修订。"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

APP = Path(__file__).resolve().parents[1] / "travel_assistant"
sys.path.insert(0, str(APP))
from experience_report import write_report
from registry import ToolRegistry
from plan_tools import register_plan_tools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("merge", "omit-return"), default="merge",
                        help="最后一次保存时合并要求，或只写入下午的修改")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        folder = Path(".") if args.scenario == "merge" else Path("runs") / args.scenario
        args.output = folder / "result.json"
    if args.output.name.lower() in {"itinerary.md", "experience.html"}:
        parser.error("--output 请为 JSON 结果指定独立的文件名。")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        registry = ToolRegistry()
        register_plan_tools(registry, root)

        def invoke(tool_name, **arguments):
            call = {"function": {"name": tool_name, "arguments": json.dumps(arguments)}}
            return json.loads(registry.execute(call))

        first = invoke("save_plan", name="itinerary.md", text="上午参观，下午散步。", expected_version="missing")
        before = (root / "itinerary.md").read_bytes()
        invalid = invoke("save_plan", name="itinerary.md", text=42, expected_version=first["version"])
        assert not invalid["ok"] and (root / "itinerary.md").read_bytes() == before
        # 在旧版本被读出后，用户先完成了另一项修改。
        peer = invoke("save_plan", name="itinerary.md", text="上午参观，16:00 前返程。", expected_version=first["version"])
        stale = invoke("save_plan", name="itinerary.md", text="下午改为室内活动。", expected_version=first["version"])
        assert stale["error"] == "version_conflict"
        latest = invoke("read_plan", name="itinerary.md")
        assert latest["version"] == peer["version"]
        revision = "上午参观，下午改为室内活动，16:00 前返程。"
        if args.scenario == "omit-return":
            revision = "下午改为室内活动。"
        fixed = invoke("save_plan", name="itinerary.md", text=revision, expected_version=latest["version"])
        after = invoke("read_plan", name="itinerary.md")
        assert fixed["ok"] and after["version"] == fixed["version"] and after["text"] == revision
        retained = "16:00 前返程" in after["text"]
        report = {"invalid_parameters": invalid, "stale_write": stale,
                  "fresh_read": latest, "revised": after, "events": registry.events}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    conclusion = "新版本写入成功，保留了 16:00 前返程的要求。" if retained else "新版本写入成功，但丢失了 16:00 前返程的要求。"
    write_report(args.output.parent, "行程修改：冲突与合并", [
        {"title": "用户先补充的要求", "text": latest["text"],
         "details": {"invalid_parameters": invalid, "stale_write": stale}},
        {"title": "保存后回读的正文", "text": after["text"], "note": conclusion, "details": report},
    ])
    (args.output.parent / "itinerary.md").write_text(after["text"], encoding="utf-8")
    print("打开结果页：", args.output.parent / "experience.html")
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("格式校验拒绝数值正文，版本校验拒绝过期修改。", conclusion)
    print("实际读写结果：", args.output.resolve())


if __name__ == "__main__":
    main()
