"""模拟保存请求没有收到反馈，再通过相同工具回读实际状态。"""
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
    parser.add_argument("--scenario", choices=("lost-reply", "before-write", "manual-edit"),
                        default="lost-reply", help="保存后丢失反馈、写入前失败或回读前手动修改")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        folder = Path(".") if args.scenario == "lost-reply" else Path("runs") / args.scenario
        args.output = folder / "result.json"
    if args.output.name.lower() in {"itinerary.md", "experience.html"}:
        parser.error("--output 请为 JSON 结果指定独立的文件名。")
    with tempfile.TemporaryDirectory() as directory:
        registry = ToolRegistry()
        register_plan_tools(registry, Path(directory))
        description, schema, save = registry.tools["save_plan"]

        def lose_first_reply(**arguments):
            registry.tools["save_plan"] = (description, schema, save)
            if args.scenario != "before-write":
                save(**arguments)
            raise TimeoutError("实验注入：保存结果没有返回")

        registry.tools["save_plan"] = (description, schema, lose_first_reply)

        def invoke(tool_name, **arguments):
            return json.loads(registry.execute({"function": {"name": tool_name, "arguments": json.dumps(arguments)}}))

        arguments = {"name": "itinerary.md", "text": "第二天 16:00 前返程。", "expected_version": "missing"}
        unknown = invoke("save_plan", **arguments)
        assert not unknown["ok"]
        if args.scenario == "before-write":
            # 此时重试会创建文件，掩盖首次请求没有写入的事实。
            retried = None
            note = "异常发生在写入前，跳过重试，直接回读。"
        else:
            retried = invoke("save_plan", **arguments)
            assert retried.get("error") == "version_conflict"
            note = "保存后故意丢失反馈，按原参数重试发生版本冲突。"
            if args.scenario == "manual-edit":
                (Path(directory) / "itinerary.md").write_text("第二天 15:00 前返程。", encoding="utf-8")
                note += "回读前，用户又将返程时间改为 15:00。"
        observed = invoke("read_plan", name="itinerary.md")
        assert observed["ok"]
        reached = observed["exists"] and observed["text"] == arguments["text"]
        if args.scenario == "lost-reply":
            assert reached
        report = {"first_feedback": unknown, "blind_retry": retried, "readback": observed,
                  "desired_state_reached": reached, "events": registry.events}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if observed["exists"]:
        (args.output.parent / "itinerary.md").write_text(observed["text"], encoding="utf-8")
        conclusion = "回读确认目标状态已经达到。" if reached else "正文与原请求不同，保留当前内容，请核对后再决定是否修改。"
    else:
        conclusion = "回读确认文件不存在，本次未导出 itinerary.md。"
        if (args.output.parent / "itinerary.md").exists():
            conclusion += "输出目录已有同名文件，已保留原样，不属于本次结果。"
    note = f"原请求为“{arguments['text']}” {note}"
    write_report(args.output.parent, "保存没有反馈，文件是否已经改变？", [
        {"title": "第一次收到的反馈", "text": unknown["error"], "note": note,
         "details": {"blind_retry": retried}},
        {"title": "回读结果", "text": observed["text"], "note": conclusion, "details": report},
    ])
    print("打开结果页：", args.output.parent / "experience.html")
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(note, conclusion)
    print("结果：", args.output.resolve())


if __name__ == "__main__":
    main()
