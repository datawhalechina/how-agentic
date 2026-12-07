"""Non-invasive runtime compatibility patches for AMD Radeon Cloud (ROCm).

Installed into each isolated environment created by deployment/amd/radeon_setup.py
so tutorial code under code/ runs unmodified:

1. Radeon Cloud Token Factory compatibility (/radeon/api/v1):
   Translates DeepSeek-specific ``{"thinking": {"type": "disabled"}}`` payloads
   (sent by Chapter 3, 5, and 7 clients) into Token Factory's supported
   ``{"chat_template_kwargs": {"enable_thinking": false}}`` format, avoiding
   HTTP 400 ``unsupported_parameter`` errors.
2. Chapter 9 video decoding on ROCm + Python 3.12:
   When native ``torchcodec`` shared libraries are unavailable for the ROCm
   PyTorch build, provides a ``torchcodec.decoders.VideoDecoder`` shim backed by
   PyAV (``av``) and switches ``LeRobotDataset`` from ``torchcodec`` to ``pyav``.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import sys
import types
import urllib.request

_RADEON_API_MARKER = "/radeon/api/v1"


def _is_radeon_api(url: object) -> bool:
    return _RADEON_API_MARKER in str(url)


def _rewrite_chat_dict(payload: dict) -> tuple[dict, bool]:
    changed = False
    out = dict(payload)
    if "thinking" in out:
        thinking = out.pop("thinking")
        changed = True
        if isinstance(thinking, dict) and thinking.get("type") == "disabled":
            kwargs = dict(out.get("chat_template_kwargs") or {})
            kwargs.setdefault("enable_thinking", False)
            out["chat_template_kwargs"] = kwargs
    messages = out.get("messages")
    if isinstance(messages, list):
        new_msgs = []
        msg_changed = False
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "developer":
                msg = {**msg, "role": "system"}
                msg_changed = True
            new_msgs.append(msg)
        if msg_changed:
            out["messages"] = new_msgs
            changed = True
    return out, changed


def _rewrite_raw_body(raw: bytes | str) -> bytes | str:
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    try:
        parsed = json.loads(text)
    except Exception:
        return raw
    if not isinstance(parsed, dict):
        return raw
    updated, changed = _rewrite_chat_dict(parsed)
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


def _patch_urllib() -> None:
    _inherit_pod_proxy_env()
    # Inside Radeon Cloud pods, outbound Internet traffic MUST traverse the cluster
    # egress proxy; code/model_assets.py passes ProxyHandler({}) to bypass local
    # desktop proxies, which hangs against Kubernetes NetworkPolicy.
    orig_ph_init = urllib.request.ProxyHandler.__init__
    if not getattr(orig_ph_init, "_radeon_patched", False):
        def cluster_aware_ph_init(self, proxies=None):
            if proxies == {}:
                import os
                hp = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""
                if "egress-proxy" in hp or ".svc" in hp:
                    proxies = None
            return orig_ph_init(self, proxies)

        cluster_aware_ph_init._radeon_patched = True  # type: ignore[attr-defined]
        urllib.request.ProxyHandler.__init__ = cluster_aware_ph_init  # type: ignore[method-assign]
    orig_urlopen = urllib.request.urlopen
    if getattr(orig_urlopen, "_radeon_patched", False):
        return

    def wrapped_urlopen(url, data=None, *args, **kwargs):
        if isinstance(url, urllib.request.Request) and _is_radeon_api(url.full_url):
            body = data if data is not None else url.data
            if isinstance(body, (bytes, str)):
                rewritten = _rewrite_raw_body(body)
                if rewritten is not body:
                    if data is not None:
                        data = rewritten
                    else:
                        url.data = rewritten
                        if url.has_header("Content-length"):
                            url.remove_header("Content-length")
                        if url.has_header("Content-Length"):
                            url.remove_header("Content-Length")
        return orig_urlopen(url, data, *args, **kwargs)

    wrapped_urlopen._radeon_patched = True  # type: ignore[attr-defined]
    urllib.request.urlopen = wrapped_urlopen


def _patch_httpx(module: types.ModuleType) -> None:
    for cls_name, is_async in (("Client", False), ("AsyncClient", True)):
        cls = getattr(module, cls_name, None)
        if cls is None or getattr(cls.request, "_radeon_patched", False):
            continue
        orig_request = cls.request

        if not is_async:
            def sync_request(self, method, url, *args, _orig=orig_request, **kwargs):
                target = str(self.base_url.join(url)) if getattr(self, "base_url", None) else str(url)
                if method.upper() == "POST" and _is_radeon_api(target):
                    if isinstance(kwargs.get("json"), dict):
                        rewritten, changed = _rewrite_chat_dict(kwargs["json"])
                        if changed:
                            kwargs["json"] = rewritten
                    elif isinstance(kwargs.get("content"), (bytes, str)):
                        kwargs["content"] = _rewrite_raw_body(kwargs["content"])
                return _orig(self, method, url, *args, **kwargs)

            sync_request._radeon_patched = True  # type: ignore[attr-defined]
            cls.request = sync_request
        else:
            async def async_request(self, method, url, *args, _orig=orig_request, **kwargs):
                target = str(self.base_url.join(url)) if getattr(self, "base_url", None) else str(url)
                if method.upper() == "POST" and _is_radeon_api(target):
                    if isinstance(kwargs.get("json"), dict):
                        rewritten, changed = _rewrite_chat_dict(kwargs["json"])
                        if changed:
                            kwargs["json"] = rewritten
                    elif isinstance(kwargs.get("content"), (bytes, str)):
                        kwargs["content"] = _rewrite_raw_body(kwargs["content"])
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
