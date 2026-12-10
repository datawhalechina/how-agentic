"""给 rc-tunnel 用的本机反向代理：把经隧道进来的请求改成"本机访问"再转给网页项目。

第 6 章片场（``code/chapter06/film_studio/app.py``）要求 ``Host`` 是 localhost / 127.0.0.1，
第 7 章灯火小镇（``code/chapter07/town/app.py``）的 POST 只放行本机 ``Origin``。rc-tunnel
不改写这两个请求头，经隧道公网地址访问时浏览器带的是 ``rc-xxxx...`` 的地址，于是全部 403。

这个代理不改 ``code/``：它监听另一个本机端口，把请求的 ``Host`` 改成
``127.0.0.1:<应用端口>``、``Origin`` / ``Referer``（有的话）改成同一个本机地址，再原样转给应用；
rc-tunnel 暴露的是代理的端口。应用自己的检查照旧生效，只是经过本机代理的请求被当成本机请求。

注意：这样一来，拿到隧道地址的人就能像在本机一样操作应用（小镇、片场本身没有访问口令），
隧道地址不要外传，用完执行 ``radeon_setup.py tunnel --stop``。

约定：
- 只用标准库；只监听 127.0.0.1；只转发到 127.0.0.1:<应用端口>，不当通用代理用
  （请求行里带完整地址时也只取路径和查询串）。
- 响应边收边发：有 Content-Length 的按长度转发，没有的（分块、流式输出）改成分块编码逐块转发，
  不会等整个响应读完；``Range`` / 206（``<video>`` 拖动进度条）原样透传。
- 应用返回指向本机地址的 ``Location`` 时改成相对地址，免得浏览器被重定向到 127.0.0.1。
- 不支持 WebSocket 等协议升级（回 501；两个项目的前端只用 fetch 轮询和 ``<video>``），
  应用发 103 Early Hints 之类的 1xx 中间响应时回 502。

一般不直接运行，由 ``python3 deployment/amd/radeon_setup.py tunnel <端口> --as-local`` 在后台启动。
"""
from __future__ import annotations

import argparse
import http.client
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

LISTEN_HOST = "127.0.0.1"
TARGET_HOST = "127.0.0.1"
# 逐跳头只对当前这段连接有效，不能转发（RFC 9110 7.6.1）；Expect 由本代理自己应答。
_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-connection",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "expect",
    }
)
_CHUNK = 64 * 1024
_MAX_CHUNKED_REQUEST = 64 * 1024 * 1024
# 应用可能长时间不出声（流式输出的间隙、慢的生成任务），给足等待时间。
_UPSTREAM_TIMEOUT = 3600


def localize_url(value: str, local: str) -> str:
    """把绝对地址的协议和主机换成 http://<local>，保留路径、查询串和锚点。"""
    try:
        parts = urlsplit(value)
    except ValueError:
        return value
    if not parts.scheme or not parts.netloc:
        return value
    return parts._replace(scheme="http", netloc=local).geturl()


def relative_location(value: str, target_port: int) -> str:
    """应用重定向到 http://127.0.0.1:<应用端口>/... 时，改成相对地址交给浏览器。"""
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        return value
    if parts.scheme in ("http", "https") and parts.hostname in ("127.0.0.1", "localhost") and port == target_port:
        rel = parts.path or "/"
        if parts.query:
            rel += "?" + parts.query
        if parts.fragment:
            rel += "#" + parts.fragment
        return rel
    return value


def _connection_tokens(value: str | None) -> set[str]:
    return {t.strip().lower() for t in (value or "").split(",") if t.strip()}


class _ClientGone(Exception):
    """浏览器在请求正文还没发完时断开。"""


class LocalOriginProxy(ThreadingHTTPServer):
    """监听 127.0.0.1:<listen_port>，转发到 127.0.0.1:<target_port>。listen_port=0 时由系统分配。"""

    daemon_threads = True

    def __init__(self, listen_port: int, target_port: int):
        if not 0 < target_port < 65536:
            raise ValueError(f"应用端口无效：{target_port}")
        self.target_port = target_port
        self.local = f"{TARGET_HOST}:{target_port}"
        super().__init__((LISTEN_HOST, listen_port), _ProxyHandler)

    def handle_error(self, request, client_address):
        # 浏览器断开、取消请求是常事（拖动视频进度条就会），不往日志里打堆栈。
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


class _ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "how-agentic-tunnel-proxy"
    # 浏览器保持的空闲连接超过这个时间就关掉，免得线程一直挂着。
    timeout = 120
    server: LocalOriginProxy

    def log_request(self, code="-", size="-"):
        # 页面每隔一两秒轮询一次，逐条记录会把日志刷满；只留错误。
        pass

    def do_GET(self):
        self._forward()

    do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_GET

    # —— 请求 ——

    def _target_path(self) -> str:
        raw = self.path
        if raw.startswith("/") or raw == "*":
            return raw
        # 请求行写成完整地址（absolute-form）时只取路径和查询串，目标永远是本机应用。
        parts = urlsplit(raw)
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        return path

    def _upstream_headers(self) -> list[tuple[str, str]]:
        local = self.server.local
        dropped = _HOP_BY_HOP | _connection_tokens(self.headers.get("Connection")) | {"host", "content-length"}
        out = [("Host", local)]
        for name, value in self.headers.items():
            lowered = name.lower()
            if lowered in dropped:
                continue
            if lowered == "origin":
                # 包括 "null"：隧道地址是公网地址、应用本身没有登录态，拿到地址的人本来就能
                # 直接构造任意 Origin 访问，在这里区分来源并不能多挡住什么。
                value = f"http://{local}"
            elif lowered == "referer":
                value = localize_url(value, local)
            out.append((name, value))
        return out

    def _read_chunked_body(self) -> bytes:
        body = bytearray()
        while True:
            line = self.rfile.readline(1024)
            try:
                size = int(line.split(b";", 1)[0].strip(), 16)
            except ValueError:
                raise ValueError("分块请求格式不对") from None
            if size < 0:
                # int() 认 "-1" 这种写法；负数会绕过下面的上限，rfile.read(-1) 还会一直读到断开。
                raise ValueError("分块请求格式不对")
            if size == 0:
                # 读掉可能有的 trailer，直到空行。
                while self.rfile.readline(1024) not in (b"\r\n", b"\n", b""):
                    pass
                return bytes(body)
            if len(body) + size > _MAX_CHUNKED_REQUEST:
                raise ValueError("请求正文过大")
            body += self.rfile.read(size)
            self.rfile.readline(1024)

    # —— 转发 ——

    def _forward(self) -> None:
        if self.headers.get("Upgrade"):
            self._reply_error(501, "本机代理不支持 WebSocket 等协议升级。", close=True)
            return
        transfer_encoding = self.headers.get("Transfer-Encoding")
        length_header = self.headers.get("Content-Length")
        chunked_body = None
        length = None
        try:
            if transfer_encoding:
                if transfer_encoding.strip().lower() != "chunked":
                    raise ValueError("不支持这种 Transfer-Encoding")
                chunked_body = self._read_chunked_body()
            elif length_header is not None:
                # 只认十进制数字：int() 还认 "+5"、"5_0" 这类写法，报错文字也不该回给浏览器。
                value = length_header.strip()
                if not (value.isascii() and value.isdigit()):
                    raise ValueError("Content-Length 无效")
                length = int(value)
        except ValueError as exc:
            # 这里的 ValueError 都是上面自己写的固定文案。正文格式不对，后面的字节已经对不上
            # 请求边界，这条连接不能再复用。
            self._reply_error(400, str(exc), close=True)
            return

        conn = http.client.HTTPConnection(TARGET_HOST, self.server.target_port, timeout=_UPSTREAM_TIMEOUT)
        try:
            try:
                conn.putrequest(self.command, self._target_path(), skip_host=True, skip_accept_encoding=True)
                for name, value in self._upstream_headers():
                    conn.putheader(name, value)
                if chunked_body is not None:
                    conn.putheader("Content-Length", str(len(chunked_body)))
                    conn.endheaders(chunked_body)
                else:
                    if length is not None:
                        conn.putheader("Content-Length", str(length))
                    conn.endheaders()
                    # 定长正文边读边发，不整块读进内存。
                    remaining = length or 0
                    while remaining > 0:
                        try:
                            piece = self.rfile.read(min(_CHUNK, remaining))
                        except OSError:
                            piece = b""
                        if not piece:
                            raise _ClientGone
                        conn.send(piece)
                        remaining -= len(piece)
                response = conn.getresponse()
            except _ClientGone:
                self.close_connection = True
                return
            except (OSError, http.client.HTTPException) as exc:
                self.log_error("转发到 %s 失败：%r", self.server.local, exc)
                # 请求正文可能还没读完，这条连接不能再复用。
                self._reply_error(502, f"连不上本机应用 {self.server.local}，请确认应用已经启动。", close=True)
                return
            self._relay(response)
        finally:
            conn.close()

    def _relay(self, response: http.client.HTTPResponse) -> None:
        status = response.status
        if 100 <= status < 200:
            # http.client 只会跳过 100 Continue；应用发 103 Early Hints 之类的中间响应时，
            # 它会被当成最终响应返回，真正的响应留在连接里读不到。这里不去猜，直接回 502
            # （两个网页项目都不发 1xx；协议升级的请求在前面已经回了 501）。
            self.log_error("应用返回了中间响应 %d，本机代理不支持", status)
            self._reply_error(502, f"本机应用返回了中间响应 {status}，本机代理不支持转发 1xx 响应。")
            return
        no_body = self.command == "HEAD" or status in (204, 304)
        upstream_chunked = response.chunked
        dropped = _HOP_BY_HOP | _connection_tokens(response.getheader("Connection"))
        has_length = False
        try:
            self.send_response_only(status, response.reason)
            for name, value in response.getheaders():
                lowered = name.lower()
                if lowered in dropped:
                    continue
                if lowered == "content-length":
                    if upstream_chunked:
                        continue
                    has_length = True
                elif lowered == "location":
                    value = relative_location(value, self.server.target_port)
                self.send_header(name, value)
            if no_body:
                self.end_headers()
                return
            if has_length:
                self.end_headers()
                self._copy_fixed(response)
            elif self.request_version == "HTTP/1.1":
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self._copy_chunked(response)
            else:
                # HTTP/1.0 的客户端不认分块编码：边收边发，发完关连接表示结束。
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self._copy_until_close(response)
        except (OSError, http.client.HTTPException):
            # 浏览器中途断开（例如拖动视频进度条会取消旧的分段请求），或应用中途断开。
            self.close_connection = True

    def _copy_fixed(self, response: http.client.HTTPResponse) -> None:
        while True:
            piece = response.read1(_CHUNK)
            if not piece:
                break
            self.wfile.write(piece)
        if response.length:
            # 应用没发完就断了：关掉连接，让浏览器知道响应不完整。
            self.close_connection = True

    def _copy_chunked(self, response: http.client.HTTPResponse) -> None:
        while True:
            # read1 有多少给多少，不会攒满再返回，所以流式输出能一块块到浏览器。
            piece = response.read1(_CHUNK)
            if not piece:
                break
            self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
        self.wfile.write(b"0\r\n\r\n")

    def _copy_until_close(self, response: http.client.HTTPResponse) -> None:
        while True:
            piece = response.read1(_CHUNK)
            if not piece:
                break
            self.wfile.write(piece)

    def _reply_error(self, status: int, message: str, close: bool = False) -> None:
        """回一个纯文本错误。close=True 时带上 Connection: close，回完关掉这条连接。"""
        body = (message + "\n").encode("utf-8")
        if close:
            self.close_connection = True
        try:
            self.send_response_only(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if close:
                self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except OSError:
            self.close_connection = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把经 rc-tunnel 进来的请求改成本机访问，再转给 127.0.0.1 上的网页项目。")
    parser.add_argument("--target-port", type=int, required=True, help="网页项目监听的本机端口，例如 18770")
    parser.add_argument("--listen-port", type=int, required=True, help="代理监听的本机端口（交给 rc-tunnel 暴露）")
    args = parser.parse_args(argv)
    server = LocalOriginProxy(args.listen_port, args.target_port)
    port = server.server_address[1]
    print(f"本机代理已启动：http://{LISTEN_HOST}:{port} -> http://{server.local}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
