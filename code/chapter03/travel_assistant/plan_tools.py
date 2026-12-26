"""只操作本次运行的行程文件；写入前检查内容版本。"""
import hashlib
import os
from pathlib import Path
import tempfile
from threading import Lock

from registry import object_schema, TEXT


def register_plan_tools(registry, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = Lock()

    def path_for(name):
        if name != "itinerary.md":
            raise ValueError("本次仅操作 itinerary.md")
        path = output / name
        if path.is_symlink():
            raise ValueError("不能操作符号链接")
        return path

    def snapshot(path):
        if not path.exists():
            return {"ok": True, "exists": False, "version": "missing", "text": ""}
        content = path.read_bytes()
        return {"ok": True, "exists": True,
                "version": hashlib.sha256(content).hexdigest(),
                "text": content.decode("utf-8")}

    def read_plan(name):
        with lock:
            return snapshot(path_for(name))

    def save_plan(name, text, expected_version):
        path = path_for(name)
        with lock:
            current = snapshot(path)
            if current["version"] != expected_version:
                return {"ok": False, "error": "version_conflict",
                        "message": "行程已变化，请重新读取后修改。"}
            # 先完整写入临时文件，再替换目标，避免留下半个文件。
            content = text.encode("utf-8")
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(content)
                os.replace(temporary, path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            # 返回刚写入的版本，避免把随后其他编辑者的改动当作本次保存。
            return {"ok": True, "name": name, "version": hashlib.sha256(content).hexdigest()}

    name_schema = {"type": "string", "enum": ["itinerary.md"]}
    registry.add("read_plan", "读取本次行程及内容版本；不存在时版本为 missing。",
                 object_schema(name=name_schema), read_plan)
    registry.add("save_plan", "保存本次行程。先读取版本，再传 expected_version；新建传 missing。",
                 object_schema(name=name_schema, text=TEXT, expected_version=TEXT), save_plan)
