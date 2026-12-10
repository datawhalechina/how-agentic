"""deployment/amd 适配脚本的单元测试：只用标准库，不连 Radeon Cloud、不调模型。

在仓库根目录运行：

    python -m unittest discover -s deployment/amd -p "test_*.py" -v

覆盖：
- rocm_runtime_patch：去掉 assistant 消息里值为 null 的推理字段；默认关思考及其开关；
  build_opener().open()（含自定义 handler 的 opener、第 2 章旅行助手的真实客户端）、urlopen()
  都被改写且只改写一次；非 Token Factory 地址不动；改写幂等。
  httpx 按它自己的拼法（base_url + 相对路径）算目标地址；只按路径判断是不是 Token Factory。
- radeon_tunnel_proxy：Host / Origin / Referer 改写、POST 正文原样转发、流式响应不被攒住、
  Range / 206 透传、Location 改成相对地址、负数分块长度和 1xx 中间响应的处理；
  有第 7 章小镇代码时，用真实小镇验证不再 403。
- radeon_setup：第 1 章缺 Tavily 密钥时补占位值；后台代理的启动、停止、已有代理时拒绝再开、
  setup_tunnel 的 expose 失败和 Ctrl+C 分支（仅 Linux，rc-tunnel 用假脚本）。
"""
from __future__ import annotations

import asyncio
import contextlib
import http.client
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import radeon_setup  # noqa: E402
import radeon_tunnel_proxy  # noqa: E402
import rocm_runtime_patch as patch  # noqa: E402  导入即安装补丁

CH02_CLIENT = ROOT / "code/chapter02/travel_assistant/model_client.py"
TF_CHAT = "https://developer.amd.com.cn/radeon/api/v1/chat/completions"
PUBLIC_HOST = "rc-abcd1234.radeon.example"
PUBLIC_ORIGIN = f"https://{PUBLIC_HOST}"
KEEP_ENV = patch._KEEP_THINKING_ENV


def tool_loop_payload() -> dict:
    """模拟工具循环第二轮：Token Factory 上一轮的回复（带 reasoning_content: null）被原样放回。"""
    return {
        "model": "Qwen4-35B-A3B",
        "stream": False,
        "tools": [{"type": "function", "function": {"name": "read_document", "parameters": {"type": "object"}}}],
        "messages": [
            {"role": "system", "content": "你是旅行规划助手。"},
            {"role": "user", "content": "读取 A.md"},
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": None,
                "reasoning": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "read_document", "arguments": '{"name": "A.md"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'},
        ],
    }


def without_keep_env():
    env = {k: v for k, v in os.environ.items() if k != KEEP_ENV}
    return mock.patch.dict(os.environ, env, clear=True)


def no_proxy_env():
    """本机测试服务器不能走系统代理：只留 no_proxy，Windows 上也就不会去读注册表里的代理设置。"""
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy") and k != KEEP_ENV}
    env["no_proxy"] = "127.0.0.1,localhost"
    return mock.patch.dict(os.environ, env, clear=True)


class _Server:
    """在后台线程里跑一个 ThreadingHTTPServer。"""

    def __init__(self, server: ThreadingHTTPServer):
        self.server = server
        self.port = server.server_address[1]
        self.thread = threading.Thread(target=server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # 代理收回上游连接、测试提前关连接时对端会被重置，属于正常情况，不打印堆栈。
        if isinstance(sys.exc_info()[1], ConnectionError):
            return
        super().handle_error(request, client_address)


def start_server(handler, **attrs) -> _Server:
    server = _QuietServer(("127.0.0.1", 0), handler)
    for key, value in attrs.items():
        setattr(server, key, value)
    return _Server(server)


# —— rocm_runtime_patch：null 推理字段、默认关思考 ——


class RewriteChatDictTest(unittest.TestCase):
    def setUp(self):
        ctx = without_keep_env()
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_去掉assistant消息里值为null的推理字段(self):
        out, changed = patch._rewrite_chat_dict(tool_loop_payload(), TF_CHAT)
        self.assertTrue(changed)
        assistant = out["messages"][2]
        self.assertNotIn("reasoning_content", assistant)
        self.assertNotIn("reasoning", assistant)
        # 其他字段原样保留（content 为 null 是合法的工具调用回复）
        self.assertIn("content", assistant)
        self.assertIsNone(assistant["content"])
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        self.assertEqual(out["messages"][3], tool_loop_payload()["messages"][3])

    def test_有内容的推理文本和其他角色不动(self):
        payload = tool_loop_payload()
        payload["messages"][2]["reasoning_content"] = "先读文件"
        payload["messages"][1]["reasoning_content"] = None
        out, _ = patch._rewrite_chat_dict(payload, TF_CHAT)
        self.assertEqual(out["messages"][2]["reasoning_content"], "先读文件")
        self.assertNotIn("reasoning", out["messages"][2])
        self.assertIn("reasoning_content", out["messages"][1])

    def test_不修改调用方传入的原对象(self):
        payload = tool_loop_payload()
        snapshot = json.dumps(payload)
        patch._rewrite_chat_dict(payload, TF_CHAT)
        self.assertEqual(json.dumps(payload), snapshot)

    def test_chat请求默认关思考(self):
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        out, changed = patch._rewrite_chat_dict(payload, TF_CHAT)
        self.assertTrue(changed)
        self.assertEqual(out["chat_template_kwargs"], {"enable_thinking": False})

    def test_默认关思考时保留已有的其他模板参数(self):
        payload = {"messages": [], "chat_template_kwargs": {"foo": 1}}
        out, _ = patch._rewrite_chat_dict(payload, TF_CHAT)
        self.assertEqual(out["chat_template_kwargs"], {"foo": 1, "enable_thinking": False})

    def test_显式开思考不被覆盖(self):
        payload = {"messages": [], "chat_template_kwargs": {"enable_thinking": True}}
        out, changed = patch._rewrite_chat_dict(payload, TF_CHAT)
        self.assertFalse(changed)
        self.assertTrue(out["chat_template_kwargs"]["enable_thinking"])

    def test_thinking字段换成模板参数(self):
        cases = [
            ({"type": "disabled"}, False),
            ({"type": "enabled"}, True),
            ({"type": "enabled", "budget_tokens": 1024}, True),
            ({"type": "OFF"}, False),
            (False, False),
            (True, True),
            (0, False),
            (1, True),
            ("disabled", False),
            ("NONE", False),
            ("Off", False),
            (" false ", False),
            ("enabled", True),
        ]
        for thinking, expected in cases:
            with self.subTest(thinking=thinking):
                out, changed = patch._rewrite_chat_dict({"messages": [], "thinking": thinking}, TF_CHAT)
                self.assertTrue(changed)
                self.assertNotIn("thinking", out)
                self.assertIs(out["chat_template_kwargs"]["enable_thinking"], expected)

    def test_thinking为null时按没写处理(self):
        out, _ = patch._rewrite_chat_dict({"messages": [], "thinking": None}, TF_CHAT)
        self.assertNotIn("thinking", out)
        self.assertIs(out["chat_template_kwargs"]["enable_thinking"], False)

    def test_环境变量能关掉默认关思考(self):
        for value in ("1", "true", "YES", "on"):
            with self.subTest(value=value), mock.patch.dict(os.environ, {KEEP_ENV: value}):
                out, changed = patch._rewrite_chat_dict({"messages": []}, TF_CHAT)
                self.assertFalse(changed)
                self.assertNotIn("chat_template_kwargs", out)
        with mock.patch.dict(os.environ, {KEEP_ENV: "0"}):
            out, _ = patch._rewrite_chat_dict({"messages": []}, TF_CHAT)
            self.assertIs(out["chat_template_kwargs"]["enable_thinking"], False)

    def test_环境变量不影响显式的thinking写法(self):
        with mock.patch.dict(os.environ, {KEEP_ENV: "1"}):
            out, _ = patch._rewrite_chat_dict({"messages": [], "thinking": {"type": "disabled"}}, TF_CHAT)
        self.assertIs(out["chat_template_kwargs"]["enable_thinking"], False)

    def test_非chat接口不加默认关思考(self):
        for url in (
            "https://developer.amd.com.cn/radeon/api/v1/messages",
            "https://developer.amd.com.cn/radeon/api/v1/embeddings",
        ):
            with self.subTest(url=url):
                out, changed = patch._rewrite_chat_dict({"model": "m", "input": "x"}, url)
                self.assertFalse(changed)
                self.assertNotIn("chat_template_kwargs", out)

    def test_只按路径判断是不是TokenFactory地址(self):
        self.assertTrue(patch._is_radeon_api(TF_CHAT))
        self.assertTrue(patch._is_radeon_api("http://127.0.0.1:9/radeon/api/v1/chat/completions?x=1"))
        self.assertFalse(patch._is_radeon_api("https://api.example.com/v1/chat/completions?next=/radeon/api/v1"))
        self.assertFalse(patch._is_radeon_api("https://api.example.com/v1/chat/completions#/radeon/api/v1"))

    def test_developer角色仍改成system(self):
        out, _ = patch._rewrite_chat_dict({"messages": [{"role": "developer", "content": "x"}]}, TF_CHAT)
        self.assertEqual(out["messages"][0]["role"], "system")

    def test_改写是幂等的(self):
        payloads = [
            tool_loop_payload(),
            {"messages": [], "thinking": {"type": "disabled"}},
            {"messages": [], "thinking": {"type": "enabled"}},
            {"messages": [], "thinking": {"type": "enabled", "budget_tokens": 10}},
            {"messages": [], "thinking": None},
            {"messages": [{"role": "developer", "content": "x"}], "chat_template_kwargs": {"foo": 1}},
        ]
        for keep in ("", "1"):
            for payload in payloads:
                with self.subTest(keep=keep, payload=payload), mock.patch.dict(os.environ, {KEEP_ENV: keep}):
                    once, _ = patch._rewrite_chat_dict(payload, TF_CHAT)
                    twice, changed = patch._rewrite_chat_dict(once, TF_CHAT)
                    self.assertFalse(changed)
                    self.assertEqual(twice, once)
                    body = json.dumps(payload).encode("utf-8")
                    first = patch._rewrite_raw_body(body, TF_CHAT)
                    self.assertIs(patch._rewrite_raw_body(first, TF_CHAT), first)

    def test_非JSON或非UTF8正文原样返回(self):
        for raw in (b"not json", b"\xff\xfe", b"[1, 2]"):
            with self.subTest(raw=raw):
                self.assertIs(patch._rewrite_raw_body(raw, TF_CHAT), raw)


class _RecordingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        self.server.records.append({"path": self.path, "headers": dict(self.headers), "body": body})
        reply = json.dumps(
            {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class UrllibPatchTest(unittest.TestCase):
    def setUp(self):
        ctx = no_proxy_env()
        ctx.start()
        self.addCleanup(ctx.stop)
        self.srv = start_server(_RecordingHandler, records=[])
        self.addCleanup(self.srv.close)
        self.base = f"http://127.0.0.1:{self.srv.port}"
        self.raw = json.dumps(tool_loop_payload()).encode("utf-8")

    def _request(self, path: str) -> urllib.request.Request:
        return urllib.request.Request(
            self.base + path, data=self.raw, headers={"Content-Type": "application/json", "Content-Length": str(len(self.raw))}
        )

    def _sent(self, index: int = -1) -> tuple[dict, dict]:
        record = self.srv.server.records[index]
        self.assertEqual(int(record["headers"]["Content-Length"]), len(record["body"]))
        return json.loads(record["body"]), record

    def test_build_opener的open也被改写(self):
        # 第 1～4 章旅行助手的写法：build_opener(NoRedirect).open(request, timeout=45)
        with urllib.request.build_opener(_NoRedirect).open(self._request("/radeon/api/v1/chat/completions"), timeout=5) as r:
            self.assertEqual(r.status, 200)
        sent, _ = self._sent()
        self.assertNotIn("reasoning_content", sent["messages"][2])
        self.assertNotIn("reasoning", sent["messages"][2])
        self.assertIs(sent["chat_template_kwargs"]["enable_thinking"], False)

    def test_urlopen改写且只改写一次(self):
        calls = []
        original = patch._rewrite_raw_body

        def counting(raw, url=""):
            calls.append(url)
            return original(raw, url)

        with mock.patch.object(patch, "_rewrite_raw_body", counting):
            with urllib.request.urlopen(self._request("/radeon/api/v1/chat/completions"), timeout=5):
                pass
            with urllib.request.urlopen(self.base + "/radeon/api/v1/chat/completions", data=self.raw, timeout=5):
                pass
        self.assertEqual(len(calls), 2)
        for index in (0, 1):
            sent, _ = self._sent(index)
            self.assertNotIn("reasoning_content", sent["messages"][2])
            self.assertIs(sent["chat_template_kwargs"]["enable_thinking"], False)

    def test_同一个Request重发时结果不变(self):
        request = self._request("/radeon/api/v1/chat/completions")
        opener = urllib.request.build_opener(_NoRedirect)
        for _ in range(2):
            with opener.open(request, timeout=5):
                pass
        self.assertEqual(self.srv.server.records[0]["body"], self.srv.server.records[1]["body"])

    def test_非TokenFactory地址不改写(self):
        with urllib.request.build_opener(_NoRedirect).open(self._request("/v1/chat/completions"), timeout=5):
            pass
        _, record = self._sent()
        self.assertEqual(record["body"], self.raw)

    def test_查询串里带TokenFactory路径的地址不改写(self):
        with urllib.request.build_opener(_NoRedirect).open(self._request("/v1/chat/completions?next=/radeon/api/v1"), timeout=5):
            pass
        _, record = self._sent()
        self.assertEqual(record["body"], self.raw)

    @unittest.skipUnless(CH02_CLIENT.is_file(), "没有第 2 章旅行助手代码")
    def test_第2章旅行助手的客户端也被改写(self):
        # 第 2～4 章的 harness 把回复里的 reasoning_content 原样放回下一轮，
        # model_client 用带 NoRedirect 的 build_opener(...).open(...) 发请求。直接调用真实代码验证。
        spec = importlib.util.spec_from_file_location("ch02_model_client", CH02_CLIENT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        client = module.ChatCompletionsClient("rc-test", self.base + "/radeon/api/v1")
        payload, reply = client.complete("Qwen4-35B-A3B", tool_loop_payload()["messages"], tool_loop_payload()["tools"])
        self.assertEqual(reply["choices"][0]["message"]["content"], "ok")
        # 调用方手里的请求对象不变，只改发出去的正文
        self.assertIsNone(payload["messages"][2]["reasoning_content"])
        sent, record = self._sent()
        self.assertEqual(record["path"], "/radeon/api/v1/chat/completions")
        self.assertNotIn("reasoning_content", sent["messages"][2])
        self.assertNotIn("reasoning", sent["messages"][2])
        self.assertEqual(sent["messages"][2]["tool_calls"][0]["id"], "call_1")
        self.assertIs(sent["chat_template_kwargs"]["enable_thinking"], False)


TF_BASE = "https://developer.amd.com.cn/radeon/api/v1"

try:
    import httpx  # 可选：装了 httpx 时再用真实的 httpx 验证一遍
except ImportError:
    httpx = None


def fake_httpx(base_url: str, merge=None) -> types.ModuleType:
    """和 httpx.Client / AsyncClient 签名相同的假类；每次新建，避免和别的用例共用打过补丁的类。"""

    class Client:
        def __init__(self):
            self.base_url = base_url

        def request(self, method, url, *args, **kwargs):
            return kwargs

    class AsyncClient(Client):
        async def request(self, method, url, *args, **kwargs):
            return kwargs

    if merge is not None:
        Client._merge_url = merge
    module = types.ModuleType("fake_httpx")
    module.Client, module.AsyncClient = Client, AsyncClient
    patch._patch_httpx(module)
    return module


class HttpxPatchTest(unittest.TestCase):
    """用同样签名的假 Client 验证 _patch_httpx 按 httpx 的拼法算出目标地址再改写；装了 httpx 时再用真的验证。"""

    def setUp(self):
        ctx = without_keep_env()
        ctx.start()
        self.addCleanup(ctx.stop)

    def assert_rewritten(self, body: dict) -> None:
        self.assertNotIn("reasoning_content", body["messages"][2])
        self.assertIs(body["chat_template_kwargs"]["enable_thinking"], False)

    def test_同步和异步Client都被改写(self):
        fake = fake_httpx("")
        self.assert_rewritten(fake.Client().request("POST", TF_CHAT, json=tool_loop_payload())["json"])
        sent = asyncio.run(fake.AsyncClient().request("POST", TF_CHAT, content=json.dumps(tool_loop_payload()).encode()))
        self.assert_rewritten(json.loads(sent["content"]))
        other = tool_loop_payload()
        self.assertIs(fake.Client().request("POST", "https://api.example.com/v1/chat/completions", json=other)["json"], other)

    def test_相对地址按httpx的拼法接在base_url后面(self):
        # httpx 把相对路径接在 base_url 后面（不是 URL join）：
        # Client(base_url=".../radeon/api/v1").post("/chat/completions") 实际发往 .../radeon/api/v1/chat/completions
        for base in (TF_BASE, TF_BASE + "/"):
            for url in ("/chat/completions", "chat/completions"):
                with self.subTest(base=base, url=url):
                    fake = fake_httpx(base)
                    self.assert_rewritten(fake.Client().request("POST", url, json=tool_loop_payload())["json"])
                    sent = asyncio.run(fake.AsyncClient().request("POST", url, json=tool_loop_payload()))
                    self.assert_rewritten(sent["json"])
        other = tool_loop_payload()
        fake = fake_httpx("https://api.example.com/v1")
        self.assertIs(fake.Client().request("POST", "/chat/completions", json=other)["json"], other)
        self.assertEqual(patch._httpx_target(fake.Client(), "/chat/completions"), "https://api.example.com/v1/chat/completions")

    def test_优先用httpx自己的merge_url(self):
        seen = []

        def merge(self, url):
            seen.append(url)
            return TF_CHAT

        fake = fake_httpx("https://api.example.com/v1", merge)
        self.assert_rewritten(fake.Client().request("POST", "/anything", json=tool_loop_payload())["json"])
        self.assertEqual(seen, ["/anything"])

    @unittest.skipUnless(httpx is not None, "没装 httpx")
    def test_真实httpx按base_url发往TokenFactory时被改写(self):
        patch._patch_httpx(httpx)
        captured = []

        def handler(request):
            captured.append((str(request.url), json.loads(request.content)))
            return httpx.Response(200, json={"ok": True})

        with httpx.Client(base_url=TF_BASE, transport=httpx.MockTransport(handler)) as client:
            client.post("/chat/completions", json=tool_loop_payload())

        async def run_async():
            async with httpx.AsyncClient(base_url=TF_BASE, transport=httpx.MockTransport(handler)) as client:
                await client.post("chat/completions", json=tool_loop_payload())

        asyncio.run(run_async())
        with httpx.Client(base_url="https://api.example.com/v1", transport=httpx.MockTransport(handler)) as client:
            client.post("/chat/completions", json=tool_loop_payload())

        self.assertEqual([url for url, _ in captured], [TF_CHAT, TF_CHAT, "https://api.example.com/v1/chat/completions"])
        self.assert_rewritten(captured[0][1])
        self.assert_rewritten(captured[1][1])
        self.assertIn("reasoning_content", captured[2][1]["messages"][2])


# —— radeon_tunnel_proxy：经隧道访问时改成本机来源 ——


class _FakeAppHandler(BaseHTTPRequestHandler):
    """模仿片场（只认本机 Host）和小镇（POST 只认本机 Origin）的检查。"""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    @property
    def local(self) -> str:
        return f"127.0.0.1:{self.server.server_address[1]}"

    def _send(self, status: int, body: bytes, content_type: str = "application/json", extra=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in extra:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != self.local:
            self._send(403, '{"detail": "仅供本机访问"}'.encode())
            return
        if self.path.startswith("/whoami"):
            info = {
                "path": self.path,
                "host": self.headers.get("Host"),
                "origin": self.headers.get("Origin"),
                "referer": self.headers.get("Referer"),
                "connection_tokens_leaked": self.headers.get("X-Hop") is not None,
            }
            self._send(200, json.dumps(info).encode())
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"5\r\nfirst\r\n")
            self.wfile.flush()
            self.server.first_sent.set()
            # 等测试确认第一块已经到了浏览器那边，再发第二块。
            self.server.release.wait(10)
            self.wfile.write(b"6\r\nsecond\r\n0\r\n\r\n")
        elif self.path == "/range":
            data = b"0123456789"
            if self.headers.get("Range") == "bytes=2-5":
                self._send(206, data[2:6], "video/mp4", [("Content-Range", "bytes 2-5/10"), ("Accept-Ranges", "bytes")])
            else:
                self._send(200, data, "video/mp4", [("Accept-Ranges", "bytes")])
        elif self.path == "/redirect":
            self._send(307, b"", extra=[("Location", f"http://{self.local}/whoami?x=1#top")])
        elif self.path == "/early-hints":
            self.wfile.write(b"HTTP/1.1 103 Early Hints\r\nLink: </style.css>; rel=preload\r\n\r\n")
            self._send(200, b"final")
        elif self.path == "/close-delimited":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"until-close")
            self.close_connection = True
        else:
            self._send(404, b"{}")

    do_HEAD = do_GET

    def do_POST(self):
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.local}":
            self._send(403, '{"error": "请求来源不符"}'.encode())
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._send(200, body, self.headers.get("Content-Type", "application/octet-stream"))


class TunnelProxyTest(unittest.TestCase):
    def setUp(self):
        self.app = start_server(_FakeAppHandler, first_sent=threading.Event(), release=threading.Event())
        self.addCleanup(self.app.close)
        self.addCleanup(self.app.server.release.set)
        self.proxy = _Server(radeon_tunnel_proxy.LocalOriginProxy(0, self.app.port))
        self.addCleanup(self.proxy.close)
        self.local = f"127.0.0.1:{self.app.port}"

    def _conn(self, port=None, timeout=5) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", port or self.proxy.port, timeout=timeout)

    def _get(self, path, headers=None, port=None):
        conn = self._conn(port)
        self.addCleanup(conn.close)
        conn.request("GET", path, headers={"Host": PUBLIC_HOST, **(headers or {})})
        response = conn.getresponse()
        return response, response.read()

    def test_直连应用时公网Host被拒绝(self):
        response, _ = self._get("/whoami", port=self.app.port)
        self.assertEqual(response.status, 403)

    def test_改写Host_Origin_Referer(self):
        response, body = self._get(
            "/whoami?a=1",
            {"Origin": PUBLIC_ORIGIN, "Referer": f"{PUBLIC_ORIGIN}/showcase?x=1", "Connection": "keep-alive, X-Hop", "X-Hop": "1"},
        )
        self.assertEqual(response.status, 200)
        info = json.loads(body)
        self.assertEqual(info["path"], "/whoami?a=1")
        self.assertEqual(info["host"], self.local)
        self.assertEqual(info["origin"], f"http://{self.local}")
        self.assertEqual(info["referer"], f"http://{self.local}/showcase?x=1")
        self.assertFalse(info["connection_tokens_leaked"])

    def test_没有Origin时不凭空添加(self):
        _, body = self._get("/whoami")
        self.assertIsNone(json.loads(body)["origin"])

    def test_POST正文原样转发且通过来源检查(self):
        payload = json.dumps({"choice": "quiet", "note": "灯火小镇 ✓"}, ensure_ascii=False).encode() + b"\x00\xff"
        conn = self._conn()
        self.addCleanup(conn.close)
        # 直连应用：公网 Origin 被拒
        direct = self._conn(self.app.port)
        self.addCleanup(direct.close)
        direct.request("POST", "/api/advance", body=payload, headers={"Origin": PUBLIC_ORIGIN, "Content-Type": "application/json"})
        rejected = direct.getresponse()
        rejected.read()
        self.assertEqual(rejected.status, 403)
        # 经代理：同一条连接连发两次，验证响应边界正确、连接能复用
        for _ in range(2):
            conn.request(
                "POST",
                "/api/advance",
                body=payload,
                headers={"Host": PUBLIC_HOST, "Origin": PUBLIC_ORIGIN, "Content-Type": "application/json"},
            )
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.read(), payload)
            self.assertEqual(response.getheader("Content-Type"), "application/json")

    def test_分块请求正文也能转发(self):
        conn = self._conn()
        self.addCleanup(conn.close)
        conn.request(
            "POST",
            "/echo",
            body=iter([b"hello ", b"world"]),
            headers={"Host": PUBLIC_HOST, "Origin": PUBLIC_ORIGIN, "Content-Type": "text/plain"},
            encode_chunked=True,
        )
        response = conn.getresponse()
        self.assertEqual((response.status, response.read()), (200, b"hello world"))

    def test_流式响应逐块转发不被攒住(self):
        conn = self._conn(timeout=3)
        self.addCleanup(conn.close)
        conn.request("GET", "/stream", headers={"Host": PUBLIC_HOST})
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Content-Type"), "text/event-stream")
        # 应用此刻只发了第一块、在等 release：代理如果把响应攒到结束才发，这里会超时。
        first = response.read1(100)
        self.assertEqual(first, b"first")
        self.assertFalse(self.app.server.release.is_set())
        self.app.server.release.set()
        self.assertEqual(response.read(), b"second")

    def test_Range和206原样透传(self):
        response, body = self._get("/range", {"Range": "bytes=2-5"})
        self.assertEqual(response.status, 206)
        self.assertEqual(response.getheader("Content-Range"), "bytes 2-5/10")
        self.assertEqual(response.getheader("Content-Length"), "4")
        self.assertEqual(body, b"2345")

    def test_HEAD请求没有正文(self):
        conn = self._conn()
        self.addCleanup(conn.close)
        conn.request("HEAD", "/range", headers={"Host": PUBLIC_HOST})
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Content-Length"), "10")
        self.assertEqual(response.read(), b"")
        # 同一条连接接着发 GET，验证 HEAD 没有把连接搞乱
        conn.request("GET", "/range", headers={"Host": PUBLIC_HOST})
        self.assertEqual(conn.getresponse().read(), b"0123456789")

    def test_指向本机的Location改成相对地址(self):
        response, _ = self._get("/redirect")
        self.assertEqual(response.status, 307)
        self.assertEqual(response.getheader("Location"), "/whoami?x=1#top")

    def test_没有长度的响应改成分块转发(self):
        response, body = self._get("/close-delimited")
        self.assertEqual(response.status, 200)
        self.assertEqual(body, b"until-close")
        self.assertEqual(response.getheader("Transfer-Encoding"), "chunked")

    def test_请求行写完整地址时也只转给本机应用(self):
        with socket.create_connection(("127.0.0.1", self.proxy.port), timeout=5) as s:
            s.sendall(f"GET http://evil.example/whoami?q=1 HTTP/1.1\r\nHost: {PUBLIC_HOST}\r\nConnection: close\r\n\r\n".encode())
            data = b""
            while chunk := s.recv(65536):
                data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        self.assertIn(b" 200 ", head.split(b"\r\n")[0])
        self.assertEqual(json.loads(body)["path"], "/whoami?q=1")

    def _raw(self, request: bytes) -> tuple[bytes, list[bytes], bytes]:
        """原样发一段请求，读到代理关连接为止（不带 Connection: close，验证是代理自己关的）。"""
        with socket.create_connection(("127.0.0.1", self.proxy.port), timeout=5) as s:
            s.sendall(request)
            data = b""
            while chunk := s.recv(65536):
                data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        status_line, *headers = head.split(b"\r\n")
        return status_line, [h.lower() for h in headers], body

    def test_分块长度为负数时报格式错误不会一直读(self):
        status_line, headers, body = self._raw(
            f"POST /echo HTTP/1.1\r\nHost: {PUBLIC_HOST}\r\nTransfer-Encoding: chunked\r\n"
            "Content-Type: text/plain\r\n\r\n-1\r\n".encode()
        )
        self.assertIn(b" 400 ", status_line)
        self.assertIn(b"connection: close", headers)
        self.assertIn("分块请求格式不对".encode(), body)

    def test_Content_Length无效时回固定文案并关连接(self):
        for value in ("abc", "-5", "+5", "5_0", "1 2"):
            with self.subTest(value=value):
                status_line, headers, body = self._raw(
                    f"POST /echo HTTP/1.1\r\nHost: {PUBLIC_HOST}\r\nContent-Type: text/plain\r\n"
                    f"Content-Length: {value}\r\n\r\n".encode()
                )
                self.assertIn(b" 400 ", status_line)
                self.assertIn(b"connection: close", headers)
                self.assertEqual(body.decode("utf-8").strip(), "Content-Length 无效")

    def test_应用发1xx中间响应时回502(self):
        response, body = self._get("/early-hints")
        self.assertEqual(response.status, 502)
        self.assertIn(b"103", body)

    def test_应用没启动时返回502(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            dead_port = s.getsockname()[1]
        dead = _Server(radeon_tunnel_proxy.LocalOriginProxy(0, dead_port))
        self.addCleanup(dead.close)
        response, body = self._get("/", port=dead.port)
        self.assertEqual(response.status, 502)
        self.assertIn(f"127.0.0.1:{dead_port}".encode(), body)

    def test_辅助函数(self):
        self.assertEqual(radeon_tunnel_proxy.localize_url("https://rc-x.example/a?b=1#c", "127.0.0.1:9"), "http://127.0.0.1:9/a?b=1#c")
        self.assertEqual(radeon_tunnel_proxy.localize_url("/relative", "127.0.0.1:9"), "/relative")
        self.assertEqual(radeon_tunnel_proxy.relative_location("http://localhost:9/x", 9), "/x")
        self.assertEqual(radeon_tunnel_proxy.relative_location("http://127.0.0.1:10/x", 9), "http://127.0.0.1:10/x")
        self.assertEqual(radeon_tunnel_proxy.relative_location("https://example.com/x", 9), "https://example.com/x")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_port(port: int, proc: subprocess.Popen, seconds: float = 20) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"进程提前退出：{proc.stdout.read() if proc.stdout else ''}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"端口 {port} 没有就绪")


TOWN = ROOT / "code/chapter07/town/app.py"


@unittest.skipUnless(TOWN.is_file(), "没有第 7 章小镇代码")
class RealTownThroughProxyTest(unittest.TestCase):
    """用真实的第 7 章小镇（只依赖标准库）验证：经代理带公网 Origin 的 POST 不再 403。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.town_port = _free_port()
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
        env["PYTHONIOENCODING"] = "utf-8"
        self.town = subprocess.Popen(
            [sys.executable, "-X", "utf8", str(TOWN), "--port", str(self.town_port), "--data", tmp.name],
            cwd=TOWN.parent,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.addCleanup(self._stop_town)
        _wait_port(self.town_port, self.town)
        self.proxy = _Server(radeon_tunnel_proxy.LocalOriginProxy(0, self.town_port))
        self.addCleanup(self.proxy.close)

    def _stop_town(self):
        self.town.terminate()
        try:
            self.town.wait(5)
        except subprocess.TimeoutExpired:
            self.town.kill()
        if self.town.stdout:
            self.town.stdout.close()

    def _post(self, port: int, path: str) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request(
                "POST",
                path,
                body=b"{}",
                headers={"Host": PUBLIC_HOST, "Origin": PUBLIC_ORIGIN, "Content-Type": "application/json"},
            )
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_经代理新建旅程不再403(self):
        status, body = self._post(self.town_port, "/api/new")
        self.assertEqual((status, body.get("error")), (403, "请求来源不符"))
        status, body = self._post(self.proxy.port, "/api/new")
        self.assertEqual(status, 200, body)
        self.assertIn("sessions", body)
        # 页面和轮询用的 GET 也正常
        conn = http.client.HTTPConnection("127.0.0.1", self.proxy.port, timeout=10)
        self.addCleanup(conn.close)
        for path in ("/", "/api/state"):
            conn.request("GET", path, headers={"Host": PUBLIC_HOST})
            response = conn.getresponse()
            response.read()
            self.assertEqual(response.status, 200, path)


# —— radeon_setup：第 1 章 Tavily 占位值、tunnel --as-local / --stop ——


class TavilyPlaceholderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dotenv = Path(tmp.name) / ".env"

    def test_没有密钥时补占位值(self):
        env = {}
        self.assertTrue(radeon_setup._fill_tavily_placeholder(env, self.dotenv))
        self.assertEqual(env["TAVILY_API_KEY"], radeon_setup.TAVILY_PLACEHOLDER)
        env = {"TAVILY_API_KEY": "  "}
        self.assertTrue(radeon_setup._fill_tavily_placeholder(env, self.dotenv))

    def test_已有密钥时不动(self):
        env = {"TAVILY_API_KEY": "tvly-real"}
        self.assertFalse(radeon_setup._fill_tavily_placeholder(env, self.dotenv))
        self.assertEqual(env["TAVILY_API_KEY"], "tvly-real")

    def test_dotenv里填了密钥时不补(self):
        for line in ("TAVILY_API_KEY=tvly-real", "export TAVILY_API_KEY = 'tvly-real'", 'TAVILY_API_KEY="tvly" # 注释'):
            with self.subTest(line=line):
                self.dotenv.write_text(f"BOOK_MODEL=x\n{line}\n", encoding="utf-8")
                env = {}
                self.assertFalse(radeon_setup._fill_tavily_placeholder(env, self.dotenv))
                self.assertNotIn("TAVILY_API_KEY", env)

    def test_dotenv里是空值或注释时照样补(self):
        for text in ("TAVILY_API_KEY=\n", "# TAVILY_API_KEY=tvly-real\n", "TAVILY_API_KEY_OLD=x\n"):
            with self.subTest(text=text):
                self.dotenv.write_text(text, encoding="utf-8")
                env = {}
                self.assertTrue(radeon_setup._fill_tavily_placeholder(env, self.dotenv))


class TunnelArgumentTest(unittest.TestCase):
    def test_as_local必须带端口(self):
        with mock.patch.dict(os.environ, {}), self.assertRaises(ValueError):
            radeon_setup.setup_tunnel(None, as_local=True)

    def test_proxy_port只和as_local一起用(self):
        with mock.patch.dict(os.environ, {}), self.assertRaises(ValueError):
            radeon_setup.setup_tunnel(18770, proxy_port=28770)

    def test_默认代理端口是应用端口加10000(self):
        app_port = next((p for p in range(20000, 25000) if radeon_setup._port_is_free(p + 10000)), None)
        if app_port is None:
            self.skipTest("20000～25000 加 10000 后都被占用")
        self.assertEqual(radeon_setup._default_proxy_port(app_port), app_port + 10000)

    def test_默认端口不可用时回退到空闲端口(self):
        # 加 10000 超出范围
        for app_port in (55536, 60000, 65535):
            with self.subTest(app_port=app_port):
                port = radeon_setup._default_proxy_port(app_port)
                self.assertTrue(1 <= port <= 65535)
                self.assertTrue(radeon_setup._port_is_free(port))
        # 加 10000 那个端口有程序在监听（自己挑一个空闲端口占住；系统分配的端口在 Windows 上可能小于 10000）
        taken = next((p for p in range(30000, 40000) if radeon_setup._port_is_free(p)), None)
        if taken is None:
            self.skipTest("30000～40000 都被占用")
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", taken))
            busy.listen()
            port = radeon_setup._default_proxy_port(taken - 10000)
            self.assertNotEqual(port, taken)
            self.assertTrue(1 <= port <= 65535)
            self.assertTrue(radeon_setup._port_is_free(port))


class TunnelExposeHintTest(unittest.TestCase):
    """不带 --as-local 的 tunnel <端口>：rc-tunnel 失败时也要提示用 tunnel --stop（不涉及代理，各平台都能测）。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name) / "home"
        self.rc = home / ".local" / "bin" / "rc-tunnel"
        self.rc.parent.mkdir(parents=True)
        self.rc.write_text("#!/bin/sh\n", encoding="utf-8")
        for ctx in (
            mock.patch.object(radeon_setup.Path, "home", return_value=home),
            mock.patch.dict(os.environ, {"HOW_AGENTIC_DATA": str(Path(tmp.name) / "data")}),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def _tunnel(self, returncode: int) -> tuple[int, str, mock.MagicMock]:
        err = io.StringIO()
        with mock.patch.object(radeon_setup.subprocess, "call", return_value=returncode) as call, \
                contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = radeon_setup.setup_tunnel(18770)
        return code, err.getvalue(), call

    def test_失败时提示先执行tunnel_stop(self):
        code, err, call = self._tunnel(1)
        self.assertEqual(code, 1)
        call.assert_called_once_with([str(self.rc), "expose", "--port", "18770"])
        self.assertIn("radeon_setup.py tunnel --stop", err)

    def test_成功时不提示(self):
        code, err, _ = self._tunnel(0)
        self.assertEqual((code, err), (0, ""))


class ProxyStateFileTest(unittest.TestCase):
    """状态文件坏掉或不是 JSON 对象时，读取、判断是否在运行、停止都不抛异常，并清掉状态文件。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = mock.patch.dict(os.environ, {"HOW_AGENTIC_DATA": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.state_file = Path(tmp.name) / "tunnel" / "proxy.json"
        self.state_file.parent.mkdir(parents=True)

    def test_没有状态文件(self):
        self.assertIsNone(radeon_setup._read_proxy_state())
        self.assertIsNone(radeon_setup._running_proxy_state())
        self.assertFalse(radeon_setup.stop_tunnel_proxy(quiet=True))

    def test_坏掉或不是对象的状态文件(self):
        for text in ("[1, 2]", '"x"', "null", "3", "not json", '{"pid": "123"}'):
            with self.subTest(text=text):
                self.state_file.write_text(text, encoding="utf-8")
                state = radeon_setup._read_proxy_state()
                self.assertIsInstance(state, dict)
                self.assertIsNone(radeon_setup._running_proxy_state())
                self.assertFalse(self.state_file.exists())
                self.state_file.write_text(text, encoding="utf-8")
                self.assertFalse(radeon_setup.stop_tunnel_proxy(quiet=True))
                self.assertFalse(self.state_file.exists())


LINUX_ONLY = unittest.skipUnless(
    Path("/proc/self/cmdline").is_file() and shutil.which("sh"), "后台代理的启停按 /proc 确认进程，只在 Linux 上测"
)

# 假 rc-tunnel：把每次调用记进 calls.log；expose 在已有隧道时照真 rc-tunnel 的样子报错退出，
# 否则记下端口、马上返回（真的 rc-tunnel 会自己转后台）；stop 清掉记录。
FAKE_RC_TUNNEL = """#!/bin/sh
dir=$(dirname "$0")
echo "$*" >> "$dir/calls.log"
case "$1" in
  expose)
    if [ -f "$dir/running" ]; then echo "a tunnel process is already running; run rc-tunnel stop first"; exit 1; fi
    echo "$3" > "$dir/running"; echo "Public URL: https://rc-fake.radeon.example";;
  stop) rm -f "$dir/running";;
esac
exit 0
"""


class _ProxyStateCase(unittest.TestCase):
    """后台代理相关用例的共用准备：临时数据目录、假应用。本身没有用例。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        env = mock.patch.dict(os.environ, {"HOW_AGENTIC_DATA": str(self.tmp / "data")})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(radeon_setup.stop_tunnel_proxy, True)
        self.app = start_server(_FakeAppHandler, first_sent=threading.Event(), release=threading.Event())
        self.addCleanup(self.app.close)
        self.state_file = self.tmp / "data" / "tunnel" / "proxy.json"

    def _get_via(self, port: int) -> int:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/whoami", headers={"Host": PUBLIC_HOST, "Origin": PUBLIC_ORIGIN})
            response = conn.getresponse()
            response.read()
            return response.status
        finally:
            conn.close()

    def _state(self) -> dict:
        return json.loads(self.state_file.read_text(encoding="utf-8"))



@LINUX_ONLY
class TunnelProxyLifecycleTest(_ProxyStateCase):
    def test_后台启动和停止(self):
        port = radeon_setup.start_tunnel_proxy(self.app.port, _free_port())
        state = self._state()
        self.assertEqual(self._get_via(port), 200)
        self.assertTrue(radeon_setup._is_tunnel_proxy_process(state["pid"]))

        self.assertTrue(radeon_setup.stop_tunnel_proxy())
        self.assertFalse(self.state_file.exists())
        self.assertFalse(radeon_setup._is_tunnel_proxy_process(state["pid"]))
        self.assertFalse(radeon_setup._port_accepts(port))
        self.assertFalse(radeon_setup.stop_tunnel_proxy(quiet=True))

    def test_已有代理在运行时再开直接报错且不动它(self):
        port = radeon_setup.start_tunnel_proxy(self.app.port, _free_port())
        first = self._state()
        with self.assertRaises(RuntimeError) as ctx:
            radeon_setup.start_tunnel_proxy(self.app.port)
        self.assertIn("tunnel --stop", str(ctx.exception))
        self.assertEqual(self._state(), first)
        self.assertTrue(radeon_setup._is_tunnel_proxy_process(first["pid"]))
        self.assertEqual(self._get_via(port), 200)

    def test_状态文件里的代理已经不在时清理后照常启动(self):
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps({"pid": os.getpid(), "app_port": 1, "proxy_port": 2}), encoding="utf-8")
        port = radeon_setup.start_tunnel_proxy(self.app.port, _free_port())
        self.assertNotEqual(self._state()["pid"], os.getpid())
        self.assertEqual(self._get_via(port), 200)

    def test_状态文件里的PID不是代理时不杀(self):
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps({"pid": os.getpid(), "app_port": 1, "proxy_port": 2}), encoding="utf-8")
        self.assertFalse(radeon_setup.stop_tunnel_proxy(quiet=True))
        self.assertFalse(self.state_file.exists())

    def test_代理端口被占用时报错(self):
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            with self.assertRaises(ValueError):
                radeon_setup.start_tunnel_proxy(self.app.port, busy.getsockname()[1])
        self.assertFalse(self.state_file.exists())


@LINUX_ONLY
class SetupTunnelTest(_ProxyStateCase):
    """走 setup_tunnel 的完整流程：rc-tunnel 换成临时目录里的假脚本，Path.home() 指过去。"""

    def setUp(self):
        super().setUp()
        home = self.tmp / "home"
        self.bin_dir = home / ".local" / "bin"
        self.bin_dir.mkdir(parents=True)
        rc = self.bin_dir / "rc-tunnel"
        rc.write_text(FAKE_RC_TUNNEL, encoding="utf-8")
        rc.chmod(0o755)
        for ctx in (mock.patch.object(radeon_setup.Path, "home", return_value=home), mock.patch.dict(os.environ)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def _calls(self) -> list[str]:
        log = self.bin_dir / "calls.log"
        return log.read_text(encoding="utf-8").splitlines() if log.exists() else []

    def test_as_local开隧道暴露代理端口_stop同时停掉(self):
        proxy_port = _free_port()
        self.assertEqual(radeon_setup.setup_tunnel(self.app.port, as_local=True, proxy_port=proxy_port), 0)
        self.assertEqual(self._calls(), [f"expose --port {proxy_port}"])
        self.assertEqual(self._get_via(proxy_port), 200)

        self.assertEqual(radeon_setup.setup_tunnel(None, stop=True), 0)
        self.assertEqual(self._calls()[-1], "stop")
        self.assertFalse(self.state_file.exists())
        self.assertFalse(radeon_setup._port_accepts(proxy_port))

    def test_已有as_local隧道时再开直接报错_不动现有隧道和代理(self):
        proxy_port = _free_port()
        radeon_setup.setup_tunnel(self.app.port, as_local=True, proxy_port=proxy_port)
        with self.assertRaises(RuntimeError) as ctx:
            radeon_setup.setup_tunnel(self.app.port, as_local=True)
        self.assertIn("tunnel --stop", str(ctx.exception))
        self.assertEqual(self._calls(), [f"expose --port {proxy_port}"])
        self.assertEqual((self.bin_dir / "running").read_text().strip(), str(proxy_port))
        self.assertEqual(self._get_via(proxy_port), 200)

    def test_安全提醒在expose之前打印(self):
        # rc-tunnel 万一占着前台不返回，用隧道期间也要已经看到提醒
        out = io.StringIO()
        seen_at_expose = []
        real_call = subprocess.call

        def record(cmd, *args, **kwargs):
            if "expose" in cmd:
                seen_at_expose.append(out.getvalue())
            return real_call(cmd, *args, **kwargs)

        with mock.patch.object(radeon_setup.subprocess, "call", side_effect=record), contextlib.redirect_stdout(out):
            radeon_setup.setup_tunnel(self.app.port, as_local=True, proxy_port=_free_port())
        self.assertEqual(len(seen_at_expose), 1)
        self.assertIn("拿到隧道地址的人", seen_at_expose[0])

    def test_expose失败时收回刚起的代理(self):
        # 隧道已经被别的端口占着（例如手动开的 rc-tunnel），expose 报 already running
        (self.bin_dir / "running").write_text("8765", encoding="utf-8")
        proxy_port = _free_port()
        self.assertEqual(radeon_setup.setup_tunnel(self.app.port, as_local=True, proxy_port=proxy_port), 1)
        self.assertEqual(self._calls(), [f"expose --port {proxy_port}"])
        self.assertFalse(self.state_file.exists())
        self.assertFalse(radeon_setup._port_accepts(proxy_port))
        self.assertEqual((self.bin_dir / "running").read_text().strip(), "8765")

    def test_expose时按CtrlC收回刚起的代理(self):
        proxy_port = _free_port()
        real_call = subprocess.call

        def interrupted(cmd, *args, **kwargs):
            if "expose" in cmd:
                raise KeyboardInterrupt
            return real_call(cmd, *args, **kwargs)

        with mock.patch.object(radeon_setup.subprocess, "call", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                radeon_setup.setup_tunnel(self.app.port, as_local=True, proxy_port=proxy_port)
        self.assertFalse(self.state_file.exists())
        self.assertFalse(radeon_setup._port_accepts(proxy_port))

    def test_等代理就绪时按CtrlC也会收回(self):
        proxy_port = _free_port()
        real_accepts = radeon_setup._port_accepts

        def interrupted(port):
            if port == proxy_port:
                # 这时状态文件应该已经记下了 PID
                self.assertTrue(self.state_file.exists())
                raise KeyboardInterrupt
            return real_accepts(port)

        with mock.patch.object(radeon_setup, "_port_accepts", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                radeon_setup.start_tunnel_proxy(self.app.port, proxy_port)
        self.assertFalse(self.state_file.exists())
        self.assertFalse(real_accepts(proxy_port))


if __name__ == "__main__":
    unittest.main()
