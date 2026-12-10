"""Non-invasive runtime compatibility patches for AMD Radeon Cloud (ROCm).

Installed into each isolated environment created by deployment/amd/radeon_setup.py
so tutorial code under code/ runs unmodified:

1. Radeon Cloud Token Factory compatibility (/radeon/api/v1):
   Translates DeepSeek-specific ``{"thinking": {"type": "disabled"}}`` payloads
   (sent by Chapter 3, 5, and 7 clients) into Token Factory's supported
   ``{"chat_template_kwargs": {"enable_thinking": false}}`` format, avoiding
   HTTP 400 ``unsupported_parameter`` errors.
   Also, for requests to /radeon/api/v1 only:
   - Drops null ``reasoning_content`` / ``reasoning`` from assistant messages.
     Token Factory replies carry ``"reasoning_content": null`` and reject the
     same field when a tool loop sends the reply back (HTTP 400 ZodError).
   - Adds ``chat_template_kwargs.enable_thinking = false`` to /chat/completions
     requests that set no thinking switch: the default Qwen4-35B-A3B thinks by
     default and Chapter 1's final answer exceeds its 45-second read timeout.
     Set ``HOW_AGENTIC_TF_KEEP_THINKING=1`` to keep the model default.
   - Hooks ``OpenerDirector.open`` so ``build_opener(...).open(...)``
     (Chapters 1-4) is covered as well as ``urlopen``.
2. Chapter 9 video decoding on ROCm + Python 3.12:
   When native ``torchcodec`` shared libraries are unavailable for the ROCm
   PyTorch build, provides a ``torchcodec.decoders.VideoDecoder`` shim backed by
   PyAV (``av``) and switches ``LeRobotDataset`` from ``torchcodec`` to ``pyav``.
3. 集群出网代理：
   - ``ProxyHandler({})`` 的调用方仍走 Pod 的出网代理（不走会一直卡住）。
   - ``raw.githubusercontent.com`` 经代理放行但连不上（第 5 章 LoCoMo 数据、A-MEM 上游文件），
     在实验台里改从 ``codeload.github.com`` 下载同一提交的源码包、取出对应文件；
     只改写 40 位固定提交的 GET 请求，各章原有的 SHA-256 校验照常生效。
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import sys
import types
import urllib.parse
import urllib.request

_RADEON_API_MARKER = "/radeon/api/v1"
# 设为 1 / true / yes / on 时，不再给 Token Factory 的 chat 请求默认关掉思考。
_KEEP_THINKING_ENV = "HOW_AGENTIC_TF_KEEP_THINKING"
_NULLABLE_REASONING_FIELDS = ("reasoning_content", "reasoning")


def _is_radeon_api(url: object) -> bool:
    # 只看路径：查询串、锚点里带 /radeon/api/v1 的别的地址不算。
    try:
        return _RADEON_API_MARKER in urllib.parse.urlsplit(str(url)).path
    except ValueError:
        return False


def _is_chat_completions(url: object) -> bool:
    # 默认关思考只针对 OpenAI 协议的 chat 接口：同一前缀下还有 /radeon/api/v1/messages
    # （Anthropic 协议）、embeddings 等，给它们加 chat_template_kwargs 可能被拒收。
    try:
        path = urllib.parse.urlsplit(str(url)).path
    except ValueError:
        return False
    return path.rstrip("/").endswith("/chat/completions")


def _keep_model_thinking() -> bool:
    return os.environ.get(_KEEP_THINKING_ENV, "").strip().lower() in ("1", "true", "yes", "on")


_THINKING_OFF_WORDS = frozenset({"disabled", "none", "off", "false"})


def _thinking_switch(value: object) -> bool | None:
    """把调用方写的 ``thinking`` 换成 enable_thinking 的取值；None 表示"等于没写"。

    关：``{"type": "disabled"}``、False / 0、字符串 disabled / none / off / false（不分大小写，
    dict 的 type 也一样）。其余写法（enabled、带 budget_tokens 等）都表示想要思考。
    """
    if value is None:
        return None
    if isinstance(value, (bool, int)):
        return bool(value)
    if isinstance(value, dict):
        value = value.get("type", "")
    if isinstance(value, str) and value.strip().lower() in _THINKING_OFF_WORDS:
        return False
    # 想要思考时一定要落成显式的 enable_thinking=true：否则 thinking 字段被去掉后，
    # 同一份请求再改写一遍时会被当成"没写开关"而加上默认关思考，改写就不幂等了。
    return True


def _rewrite_chat_dict(payload: dict, url: object = "") -> tuple[dict, bool]:
    """改写发往 Token Factory 的 JSON 请求；返回 (新请求, 是否有改动)。

    改写是幂等的：对改写过的结果再改写一次不会有任何变化（urllib、httpx 各只改写一次，
    但调用方可能拿同一个 Request 重试）。``url`` 用来判断是不是 /chat/completions。
    """
    changed = False
    out = dict(payload)
    if "thinking" in out:
        switch = _thinking_switch(out.pop("thinking"))
        changed = True
        if switch is not None:
            kwargs = dict(out.get("chat_template_kwargs") or {})
            kwargs.setdefault("enable_thinking", switch)
            out["chat_template_kwargs"] = kwargs
    if _is_chat_completions(url) and not _keep_model_thinking():
        kwargs = out.get("chat_template_kwargs")
        if kwargs is None or (isinstance(kwargs, dict) and "enable_thinking" not in kwargs):
            out["chat_template_kwargs"] = {**(kwargs or {}), "enable_thinking": False}
            changed = True
    messages = out.get("messages")
    if isinstance(messages, list):
        new_msgs = []
        msg_changed = False
        for msg in messages:
            if isinstance(msg, dict):
                fixed = msg
                if msg.get("role") == "developer":
                    fixed = {**fixed, "role": "system"}
                if msg.get("role") == "assistant" and any(
                    field in msg and msg[field] is None for field in _NULLABLE_REASONING_FIELDS
                ):
                    # 只去掉 null；有内容的推理文本照原样带回，交给服务端决定怎么用。
                    fixed = {
                        k: v for k, v in fixed.items() if not (k in _NULLABLE_REASONING_FIELDS and v is None)
                    }
                if fixed is not msg:
                    msg_changed = True
                msg = fixed
            new_msgs.append(msg)
        if msg_changed:
            out["messages"] = new_msgs
            changed = True
    return out, changed


def _rewrite_raw_body(raw: bytes | str, url: object = "") -> bytes | str:
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        parsed = json.loads(text)
    except Exception:
        return raw
    if not isinstance(parsed, dict):
        return raw
    updated, changed = _rewrite_chat_dict(parsed, url)
    if not changed:
        return raw
    encoded = json.dumps(updated, ensure_ascii=False)
    return encoded.encode("utf-8") if isinstance(raw, bytes) else encoded


def _inherit_pod_proxy_env() -> None:
    import os
    from pathlib import Path

    env_file = Path("/proc/1/environ")
    if not env_file.is_file():
        return
    try:
        for item in env_file.read_bytes().split(b"\x00"):
            if b"=" not in item:
                continue
            k, v = item.decode("utf-8", errors="ignore").split("=", 1)
            if k in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy", "PIP_INDEX_URL", "HF_ENDPOINT") and not os.environ.get(k):
                os.environ[k] = v
    except OSError:
        pass


def _in_radeon_pod() -> bool:
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""
    return "egress-proxy" in proxy or ".svc" in proxy


_GITHUB_RAW_HOST = "raw.githubusercontent.com"
_GITHUB_ARCHIVE_URL = "https://codeload.github.com/{owner}/{repo}/zip/{ref}"


def _github_raw_from_archive(opener, url: str, open_args: tuple, open_kwargs: dict):
    """把 raw.githubusercontent.com/<owner>/<repo>/<40 位提交号>/<path> 换成同一提交的 codeload 源码包里的文件。

    只改写固定提交，其他地址返回 None、原样请求：教程里的 raw 地址都是固定提交；分支名等可变 ref
    每取一个文件就要下载整个仓库包（有的仓库包几百 MB），``refs/heads/<分支>`` 这种写法也拆不出 ref。
    源码包缓存在 $XDG_CACHE_HOME/how-agentic-rocm/github/ 下，同一提交的多个文件只下载一次；
    下载完先确认能当 zip 打开才放进缓存，缓存的包坏了删掉重下一次。文件不在包里时按原地址的 404 处理。
    """
    import email.message
    import io
    import re
    import shutil
    import tempfile
    import urllib.error
    import urllib.response
    import zipfile
    from pathlib import Path

    parts = urllib.parse.urlsplit(url).path.lstrip("/").split("/", 3)
    if len(parts) < 4:
        return None
    owner, repo, ref, member = parts
    if re.fullmatch(r"[0-9a-f]{40}", ref) is None:
        return None
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "how-agentic-rocm/github" / owner / repo
    archive = cache / f"{ref}.zip"
    archive_url = _GITHUB_ARCHIVE_URL.format(owner=owner, repo=repo, ref=ref)

    def download() -> None:
        cache.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=cache, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as fh, opener.open(archive_url, None, *open_args, **open_kwargs) as resp:
                shutil.copyfileobj(resp, fh)
            try:
                with zipfile.ZipFile(tmp_name):
                    pass
            except zipfile.BadZipFile:
                raise urllib.error.URLError(f"{archive_url} 返回的不是有效的 zip 源码包") from None
            os.replace(tmp_name, archive)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def read_member() -> bytes:
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            if not names:
                raise zipfile.BadZipFile("源码包是空的")
            root = names[0].split("/", 1)[0]
            return zf.read(f"{root}/{urllib.parse.unquote(member)}")

    headers = email.message.Message()
    if not archive.is_file():
        download()
    try:
        try:
            data = read_member()
        except zipfile.BadZipFile:
            # 缓存的包坏了（例如写到一半磁盘满了）：删掉重下一次，不让它一直坏下去。
            archive.unlink(missing_ok=True)
            download()
            data = read_member()
    except KeyError:
        raise urllib.error.HTTPError(url, 404, "Not Found", headers, None) from None
    headers["Content-Type"] = "application/octet-stream"
    headers["Content-Length"] = str(len(data))
    return urllib.response.addinfourl(io.BytesIO(data), headers, url, 200)


def _patch_urllib() -> None:
    _inherit_pod_proxy_env()
    # Inside Radeon Cloud pods, outbound Internet traffic MUST traverse the cluster
    # egress proxy; code/model_assets.py passes ProxyHandler({}) to bypass local
    # desktop proxies, which hangs against Kubernetes NetworkPolicy.
    orig_ph_init = urllib.request.ProxyHandler.__init__
    if not getattr(orig_ph_init, "_radeon_patched", False):
        def cluster_aware_ph_init(self, proxies=None):
            if proxies == {} and _in_radeon_pod():
                proxies = None
            return orig_ph_init(self, proxies)

        cluster_aware_ph_init._radeon_patched = True  # type: ignore[attr-defined]
        urllib.request.ProxyHandler.__init__ = cluster_aware_ph_init  # type: ignore[method-assign]
    # 改写点放在 OpenerDirector.open：urlopen() 内部也是 build_opener().open()，第 1～4 章
    # 的 build_opener(NoRedirect).open(request) 也走这里，这样每个请求只经过一次改写。
    # 以前包的是 urlopen，拦不到 build_opener 这条路。
    orig_open = urllib.request.OpenerDirector.open
    if getattr(orig_open, "_radeon_patched", False):
        return

    def wrapped_open(self, fullurl, data=None, *args, **kwargs):
        is_request = isinstance(fullurl, urllib.request.Request)
        target = fullurl.full_url if is_request else fullurl
        # 只改写 GET：带正文的请求、HEAD / DELETE 等原样发出。
        if (data is None and not (is_request and (fullurl.data is not None or fullurl.get_method() != "GET"))
                and urllib.parse.urlsplit(str(target)).hostname == _GITHUB_RAW_HOST and _in_radeon_pod()):
            served = _github_raw_from_archive(self, str(target), args, kwargs)
            if served is not None:
                return served
        if _is_radeon_api(target):
            body = data if data is not None else (fullurl.data if is_request else None)
            if isinstance(body, (bytes, str)):
                rewritten = _rewrite_raw_body(body, target)
                if rewritten is not body:
                    if data is not None:
                        data = rewritten
                    else:
                        # Request.data 的 setter 会顺带删掉按旧正文算的 Content-length。
                        fullurl.data = rewritten
        return orig_open(self, fullurl, data, *args, **kwargs)

    wrapped_open._radeon_patched = True  # type: ignore[attr-defined]
    urllib.request.OpenerDirector.open = wrapped_open  # type: ignore[method-assign]


def _httpx_target(client: object, url: object) -> str:
    """算出 httpx 这次请求实际发往的地址，用来判断要不要改写。

    httpx 拼相对地址不是 URL join：它把 base_url 补成以 / 结尾，再接上去掉开头 / 的相对路径
    （Client._merge_url）。所以 ``Client(base_url=".../radeon/api/v1").post("/chat/completions")``
    实际发往 ``/radeon/api/v1/chat/completions``；按 join 算会得到 ``/chat/completions``，
    补丁就漏改了。优先直接用 httpx 自己的 _merge_url，没有时按同样的规则拼。
    """
    merge = getattr(client, "_merge_url", None)
    if callable(merge):
        try:
            return str(merge(url))
        except Exception:
            pass
    text = str(url)
    base = str(getattr(client, "base_url", None) or "")
    try:
        absolute = bool(urllib.parse.urlsplit(text).scheme)
    except ValueError:
        absolute = False
    if absolute or not base:
        return text
    return base.rstrip("/") + "/" + text.lstrip("/")


def _patch_httpx(module: types.ModuleType) -> None:
    for cls_name, is_async in (("Client", False), ("AsyncClient", True)):
        cls = getattr(module, cls_name, None)
        if cls is None or getattr(cls.request, "_radeon_patched", False):
            continue
        orig_request = cls.request

        if not is_async:
            def sync_request(self, method, url, *args, _orig=orig_request, **kwargs):
                target = _httpx_target(self, url)
                if method.upper() == "POST" and _is_radeon_api(target):
                    if isinstance(kwargs.get("json"), dict):
                        rewritten, changed = _rewrite_chat_dict(kwargs["json"], target)
                        if changed:
                            kwargs["json"] = rewritten
                    elif isinstance(kwargs.get("content"), (bytes, str)):
                        kwargs["content"] = _rewrite_raw_body(kwargs["content"], target)
                return _orig(self, method, url, *args, **kwargs)

            sync_request._radeon_patched = True  # type: ignore[attr-defined]
            cls.request = sync_request
        else:
            async def async_request(self, method, url, *args, _orig=orig_request, **kwargs):
                target = _httpx_target(self, url)
                if method.upper() == "POST" and _is_radeon_api(target):
                    if isinstance(kwargs.get("json"), dict):
                        rewritten, changed = _rewrite_chat_dict(kwargs["json"], target)
                        if changed:
                            kwargs["json"] = rewritten
                    elif isinstance(kwargs.get("content"), (bytes, str)):
                        kwargs["content"] = _rewrite_raw_body(kwargs["content"], target)
                return await _orig(self, method, url, *args, **kwargs)

            async_request._radeon_patched = True  # type: ignore[attr-defined]
            cls.request = async_request


def _build_pyav_torchcodec_shim() -> tuple[types.ModuleType, types.ModuleType]:
    root_mod = types.ModuleType("torchcodec")
    root_mod.__version__ = "0.4.0+pyav.rocm"
    root_mod.__path__ = []  # mark as package
    decoders_mod = types.ModuleType("torchcodec.decoders")

    class VideoDecoder:
        """O(1)-memory PyAV-backed drop-in for ``torchcodec.decoders.VideoDecoder``.

        Seeks near the target timestamp and decodes only the requested frame so
        large multi-episode MP4 chunks never exhaust container RAM.
        """

        def __init__(self, source: str, num_ffmpeg_threads: int = 2, **_kwargs):
            self._path = str(source)
            self._threads = max(1, int(num_ffmpeg_threads or 1))

        def __len__(self) -> int:
            import av

            with av.open(self._path) as container:
                stream = container.streams.video[0]
                if stream.frames and stream.frames > 0:
                    return int(stream.frames)
                fps = float(stream.average_rate or 30)
                if stream.duration and stream.time_base:
                    return int(round(float(stream.duration * stream.time_base) * fps))
                return sum(1 for _ in container.decode(stream))

        def __getitem__(self, index: int):
            import av
            import torch

            if index < 0:
                index += len(self)
            with av.open(self._path) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                stream.thread_count = self._threads
                fps = float(stream.average_rate or 30)
                tb = float(stream.time_base) if stream.time_base else (1.0 / fps)
                target_sec = index / fps
                if index > 15 and stream.time_base:
                    seek_pts = max(0, int((target_sec - 1.0) / tb))
                    container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
                last_arr = None
                cur_idx = 0
                for frame in container.decode(stream):
                    if frame.pts is not None and stream.time_base is not None:
                        f_idx = int(round(float(frame.pts * stream.time_base) * fps))
                    else:
                        f_idx = cur_idx
                    cur_idx = f_idx + 1
                    if f_idx >= index:
                        arr = frame.to_ndarray(format="rgb24")
                        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
                    last_arr = frame
                if last_arr is not None:
                    arr = last_arr.to_ndarray(format="rgb24")
                    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
            raise IndexError(f"Frame index {index} out of range for {self._path}")
    decoders_mod.VideoDecoder = VideoDecoder  # type: ignore[attr-defined]
    root_mod.decoders = decoders_mod  # type: ignore[attr-defined]
    return root_mod, decoders_mod


def _native_torchcodec_works() -> bool:
    if getattr(_native_torchcodec_works, "_cached", None) is not None:
        return _native_torchcodec_works._cached  # type: ignore[attr-defined]
    try:
        for finder in sys.meta_path:
            if isinstance(finder, _RadeonCompatFinder):
                continue
            spec = finder.find_spec("torchcodec", None)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                sys.modules["torchcodec"] = module
                spec.loader.exec_module(module)
                _native_torchcodec_works._cached = True  # type: ignore[attr-defined]
                return True
    except Exception:
        for key in [k for k in sys.modules if k == "torchcodec" or k.startswith("torchcodec.")]:
            sys.modules.pop(key, None)
    _native_torchcodec_works._cached = False  # type: ignore[attr-defined]
    return False


def _decode_video_frames_pyav_direct(video_path, timestamps, tolerance_s):
    import av
    import torch

    first_ts = float(min(timestamps))
    last_ts = float(max(timestamps))
    loaded_frames = []
    loaded_ts = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 2
        fps = float(stream.average_rate or 30)
        tb = float(stream.time_base) if stream.time_base else (1.0 / fps)
        if first_ts > 0.6 and stream.time_base:
            seek_pts = max(0, int((first_ts - 0.5) / tb))
            container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
        idx = 0
        for frame in container.decode(stream):
            cur_ts = float(frame.pts * stream.time_base) if (frame.pts is not None and stream.time_base is not None) else (idx / fps)
            idx += 1
            if cur_ts >= first_ts - max(tolerance_s, 0.2):
                arr = frame.to_ndarray(format="rgb24")
                loaded_frames.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
                loaded_ts.append(cur_ts)
            if cur_ts >= last_ts + 1e-4 and loaded_frames:
                break
    if not loaded_frames:
        raise RuntimeError(f"No video frames decoded from {video_path} for timestamps {timestamps}")
    q_ts = torch.tensor(timestamps, dtype=torch.float64)
    l_ts = torch.tensor(loaded_ts, dtype=torch.float64)
    dist = torch.cdist(q_ts[:, None], l_ts[:, None], p=1)
    min_d, argmin_d = dist.min(1)
    if not (min_d < tolerance_s).all():
        raise ValueError(f"Query timestamps exceed tolerance {tolerance_s}: max_err={float(min_d.max()):.4f}s")
    stacked = torch.stack([loaded_frames[int(i)] for i in argmin_d])
    return stacked.to(torch.float32) / 255.0


def _patch_lerobot_video_utils(module: types.ModuleType) -> None:
    orig_fn = getattr(module, "decode_video_frames", None)
    if orig_fn is None or getattr(orig_fn, "_radeon_patched", False):
        return

    def wrapped_decode(video_path, timestamps, tolerance_s, backend=None):
        if not _native_torchcodec_works():
            return _decode_video_frames_pyav_direct(video_path, timestamps, tolerance_s)
        return orig_fn(video_path, timestamps, tolerance_s, backend)

    wrapped_decode._radeon_patched = True  # type: ignore[attr-defined]
    module.decode_video_frames = wrapped_decode  # type: ignore[attr-defined]


def _patch_lerobot_dataset(module: types.ModuleType) -> None:
    if "lerobot.datasets.video_utils" in sys.modules:
        _patch_lerobot_video_utils(sys.modules["lerobot.datasets.video_utils"])
    cls = getattr(module, "LeRobotDataset", None)
    if cls is None or getattr(cls.__init__, "_radeon_patched", False):
        return
    orig_init = cls.__init__

    def wrapped_init(self, *args, **kwargs):
        if kwargs.get("video_backend") == "torchcodec" and not _native_torchcodec_works():
            kwargs["video_backend"] = "pyav"
        return orig_init(self, *args, **kwargs)

    wrapped_init._radeon_patched = True  # type: ignore[attr-defined]
    cls.__init__ = wrapped_init

class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, wrapped_loader, callback):
        self._wrapped = wrapped_loader
        self._callback = callback

    def create_module(self, spec):
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        self._callback(module)


class _ShimLoader(importlib.abc.Loader):
    def __init__(self, factory):
        self._factory = factory

    def create_module(self, spec):
        return self._factory(spec.name)

    def exec_module(self, module):
        pass


class _RadeonCompatFinder(importlib.abc.MetaPathFinder):
    _active = False

    def find_spec(self, fullname, path, target=None):
        if self._active:
            return None
        if fullname in ("torchcodec", "torchcodec.decoders"):
            self._active = True
            try:
                if _native_torchcodec_works():
                    return None
            finally:
                self._active = False
            root_mod, decoders_mod = _build_pyav_torchcodec_shim()
            root_spec = importlib.machinery.ModuleSpec(
                "torchcodec", _ShimLoader(lambda _n: root_mod), is_package=True
            )
            dec_spec = importlib.machinery.ModuleSpec(
                "torchcodec.decoders", _ShimLoader(lambda _n: decoders_mod), is_package=False
            )
            root_mod.__spec__ = root_spec
            decoders_mod.__spec__ = dec_spec
            sys.modules.setdefault("torchcodec", root_mod)
            sys.modules.setdefault("torchcodec.decoders", decoders_mod)
            return root_spec if fullname == "torchcodec" else dec_spec

        if fullname not in ("httpx", "lerobot.datasets.video_utils", "lerobot.datasets.lerobot_dataset"):
            return None

        self._active = True
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec and spec.loader:
                    cb = (
                        _patch_httpx
                        if fullname == "httpx"
                        else (_patch_lerobot_video_utils if fullname == "lerobot.datasets.video_utils" else _patch_lerobot_dataset)
                    )
                    spec.loader = _PostImportLoader(spec.loader, cb)
                    return spec
        finally:
            self._active = False
        return None


def install_patches() -> None:
    _patch_urllib()
    if not any(isinstance(f, _RadeonCompatFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _RadeonCompatFinder())
    if "httpx" in sys.modules:
        _patch_httpx(sys.modules["httpx"])
    if "lerobot.datasets.video_utils" in sys.modules:
        _patch_lerobot_video_utils(sys.modules["lerobot.datasets.video_utils"])
    if "lerobot.datasets.lerobot_dataset" in sys.modules:
        _patch_lerobot_dataset(sys.modules["lerobot.datasets.lerobot_dataset"])


install_patches()
