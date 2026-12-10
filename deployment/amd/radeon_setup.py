"""AMD Radeon Cloud (ROCm) environment, model, Token Factory, and tunnel helper.

Designed for Radeon Cloud's ``PyTorch · Latest`` image (Ubuntu 24.04, Python 3.12,
ROCm 10.1+, PyTorch 2.14+rocm) without modifying any source file under ``code/``:

- Inherits container proxy & mirror variables from ``/proc/1/environ`` when run
  from a non-interactive SSH session.
- Keeps temporary files, pip cache, and model weights off the 4 GiB ``/tmp`` tmpfs,
  preferring ``/workspace/how-agentic-data`` when ``/workspace`` is available.
- Creates isolated per-chapter virtual environments via
  ``python3 -m venv --system-site-packages --without-pip`` and pins the system
  ROCm ``torch`` / ``torchvision`` / ``torchaudio`` / ``triton`` wheels so ``pip``
  never downloads CUDA/CPU PyTorch wheels.
- Installs ``deployment/amd/rocm_runtime_patch.py`` (via ``.pth`` hook) into each
  environment so Radeon Token Factory (``/radeon/api/v1``), cluster proxy downloads,
  and Chapter 9 ``pyav`` video decoding work transparently.
- Auto-detects read-only ``/models`` mounts (symlinking SHA-256-verified weights
  with zero disk copy) and falls back to ModelScope domestic downloads.
- ``tunnel <port> --as-local`` starts a background local reverse proxy
  (``radeon_tunnel_proxy.py``) that rewrites Host / Origin to the local address,
  so Chapter 6 Film Studio and Chapter 7 Lantern Town work through rc-tunnel;
  rerunning it while that tunnel is up only retargets the proxy (same public URL);
  ``tunnel --stop`` stops both the tunnel and the proxy.
- Rebuilds tiktoken's ``cl100k_base`` cache from a ModelScope copy of the same
  vocabulary (the original download host is blocked), verified by SHA-256.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUTODL = ROOT / "deployment/autodl"
MOUNTED_MODELS = Path("/models")
TOKEN_FACTORY_BASE_URL = "https://developer.amd.com.cn/radeon/api/v1"
DEFAULT_TF_MODEL = "Qwen4-35B-A3B"
# 第 1 章缺 TAVILY_API_KEY 会直接退出；实验台上 Tavily 被拦，run ch01 时补这个占位值。
TAVILY_PLACEHOLDER = "placeholder"
TUNNEL_PROXY_SCRIPT = HERE / "radeon_tunnel_proxy.py"
# 第 3、4 章旅行助手和第 5 章 5-1、5-3、5-4 用 tiktoken 的 cl100k_base，tiktoken 从
# openaipublic.blob.core.windows.net 下载编码文件，实验台的出网代理拦截这个域名（403）。
# 这里用 ModelScope 上同一词表的 vocab.json 重建编码文件，按 tiktoken 自带的 SHA-256 核对后放进它的缓存目录。
TIKTOKEN_CL100K_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
TIKTOKEN_CL100K_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
TIKTOKEN_CL100K_VOCAB = "https://modelscope.cn/models/yanghaitao/tiktoken_cl100k_base/resolve/master/vocab.json"
TIKTOKEN_CL100K_RANKS = 100256
# 真正调用 cl100k_base 的环境（各自目录下有 tiktoken.get_encoding("cl100k_base")）；别的环境不去准备，
# ModelScope 卡住时也不拖慢它们。
TIKTOKEN_PROFILES = frozenset({"ch03", "ch04", "retrieval", "history", "relations", "summary"})
TIKTOKEN_DOWNLOAD_TIMEOUT = 20
sys.path.insert(0, str(HERE))
import rocm_runtime_patch as _radeon_runtime_patch  # noqa: E402, F401

TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"

_PASSTHROUGH_PID1_VARS = (
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "no_proxy",
    "PIP_INDEX_URL", "HF_ENDPOINT", "HF_HUB_DISABLE_XET",
    "TORCH_BLAS_PREFER_HIPBLASLT",
    "FRP_BROKER_URL", "FRP_BROKER_TLS_SERVER_NAME", "RC_TUNNEL_CA_FILE",
)


def inherit_container_env() -> dict[str, str]:
    """Populate missing container proxy/mirror env vars in plain SSH shells."""
    injected = {}
    environ_file = Path("/proc/1/environ")
    if environ_file.is_file():
        try:
            raw = environ_file.read_bytes().split(b"\x00")
            for entry in raw:
                if b"=" not in entry:
                    continue
                k, v = entry.decode("utf-8", errors="ignore").split("=", 1)
                if k in _PASSTHROUGH_PID1_VARS and not os.environ.get(k):
                    os.environ[k] = v
                    injected[k] = v
        except OSError:
            pass
    os.environ.setdefault("PIP_INDEX_URL", TSINGHUA_PYPI)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    return injected


def default_data_dir() -> Path:
    if os.environ.get("HOW_AGENTIC_DATA"):
        return Path(os.environ["HOW_AGENTIC_DATA"]).resolve()
    ws = Path("/workspace")
    if ws.is_dir() and os.access(ws, os.W_OK):
        return ws / "how-agentic-data"
    return Path.home() / "how-agentic-data"


def default_envs_dir() -> Path:
    if os.environ.get("HOW_AGENTIC_ENVS"):
        return Path(os.environ["HOW_AGENTIC_ENVS"]).resolve()
    # Keep environments on the 190 GiB container rootfs so they do not crowd a 25 GB PVC.
    return Path("/opt/how-agentic-rocm/envs") if os.access("/opt", os.W_OK) else (default_data_dir() / "envs")


def rocm_profiles() -> dict[str, dict]:
    base = json.loads((AUTODL / "environments.json").read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for name, spec in base.items():
        out[name] = {
            "title": spec["title"],
            "cwd": spec["cwd"],
            "requirements": list(spec["requirements"]),
            "imports": list(spec["imports"]),
            "gpu": False,
        }
    out["writer"] = {
        "title": "实验5-5 记忆整理 Qwen3-4B LoRA 微调 (ROCm GPU)",
        "cwd": "code/chapter05/5-5_memory_writer",
        "requirements": ["code/chapter05/5-5_memory_writer/requirements.txt"],
        "imports": ["torch", "transformers", "peft", "accelerate", "safetensors", "fastapi", "httpx"],
        "gpu": True,
    }
    out["food"] = {
        "title": "实验9-2 SmolVLA 策略训练与导出 (ROCm GPU + PyAV 补丁)",
        "cwd": "code/chapter09",
        "requirements": ["code/chapter09/constraints-train.txt"],
        "extra_no_deps": ["lerobot==0.4.4"],
        "imports": ["torch", "lerobot", "av", "transformers", "torchcodec"],
        "gpu": True,
    }
    out["ch08-eval"] = {
        "title": "第8章 已训练 GRPO/GiGPO 策略 ROCm 推理评测对比（在线 RL 训练受单卡内存/显存限制禁用）",
        "cwd": "code/chapter08",
        "requirements": [],
        "extra_packages": ["transformers==4.57.3", "accelerate==1.15.0", "safetensors==0.8.0", "sympy==1.14.0", "pyarrow==25.0.1"],
        "imports": ["torch", "transformers", "sympy", "pyarrow"],
        "gpu": True,
    }
    return out


def runtime_env(venv_dir: Path | None = None) -> dict[str, str]:
    inherit_container_env()
    data = default_data_dir()
    tmp_dir = data / "tmp"
    cache_dir = data / "cache"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        TMPDIR=str(tmp_dir),
        PIP_CACHE_DIR=str(cache_dir / "pip"),
        PIP_INDEX_URL=env.get("PIP_INDEX_URL", TSINGHUA_PYPI),
        HF_HOME=str(cache_dir / "huggingface"),
        HF_HUB_CACHE=str(cache_dir / "huggingface/hub"),
        XDG_CACHE_HOME=str(cache_dir / "xdg"),
        TRITON_CACHE_DIR=str(cache_dir / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache_dir / "torchinductor"),
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        TIKTOKEN_CACHE_DIR=str(cache_dir / "tiktoken"),
        OMP_NUM_THREADS="4",
    )
    if venv_dir is not None:
        env["VIRTUAL_ENV"] = str(venv_dir)
        env["PATH"] = f"{venv_dir / 'bin'}:{env.get('PATH', '')}"
    return env


def _rocm_pin_lines() -> list[str]:
    pins = []
    for pkg in ("torch", "torchvision", "torchaudio", "triton"):
        try:
            pins.append(f"{pkg}=={md.version(pkg)}")
        except md.PackageNotFoundError:
            pass
    return pins


_SKIP_REQ_PREFIXES = (
    "nvidia-",
    "torch==",
    "torchvision==",
    "torchaudio==",
    "triton==",
    "torchcodec==",
    "lerobot==",
    "lerobot[",
)


def _filter_requirement_file(source: Path, dest_dir: Path, counter: list[int]) -> Path:
    counter[0] += 1
    out_path = dest_dir / f"req-{counter[0]}.txt"
    cleaned: list[str] = []
    for raw_line in source.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith(("--index-url", "--extra-index-url")):
            continue
        if stripped.startswith(("-r ", "-c ")):
            opt, rel = stripped.split(maxsplit=1)
            nested = _filter_requirement_file((source.parent / rel).resolve(), dest_dir, counter)
            cleaned.append(f"{opt} {nested}")
            continue
        pkg_token = stripped.split(";")[0].strip()
        if any(pkg_token.startswith(p) for p in _SKIP_REQ_PREFIXES):
            continue
        cleaned.append(raw_line)
    out_path.write_text("\n".join(cleaned) + ("\n" if cleaned else ""), encoding="utf-8")
    return out_path


def _install_runtime_patch(venv_dir: Path) -> None:
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site_dir = venv_dir / "lib" / ver / "site-packages"
    site_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "rocm_runtime_patch.py", site_dir / "rocm_runtime_patch.py")
    (site_dir / "how_agentic_rocm.pth").write_text("import rocm_runtime_patch\n", encoding="utf-8")
    tc_dist = site_dir / "torchcodec-0.4.0.dist-info"
    tc_dist.mkdir(parents=True, exist_ok=True)
    (tc_dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: torchcodec\nVersion: 0.4.0\n", encoding="utf-8"
    )

def _profile_signature(spec: dict) -> str:
    h = hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    h.update((HERE / "rocm_runtime_patch.py").read_bytes())
    for rel in spec.get("requirements", []):
        p = ROOT / rel
        h.update(p.read_bytes())
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(("-r ", "-c ")):
                _, sub = line.strip().split(maxsplit=1)
                h.update((p.parent / sub).read_bytes())
    return h.hexdigest()


def install_profile(name: str) -> Path:
    specs = rocm_profiles()
    if name not in specs:
        raise ValueError(f"未知环境名：{name}（可选：{', '.join(specs)}）")
    spec = specs[name]
    venv_dir = default_envs_dir() / name
    py = venv_dir / "bin/python"
    receipt = venv_dir / "how-agentic-rocm.json"
    expected_sig = _profile_signature(spec)
    env = runtime_env(venv_dir)

    if py.is_file() and receipt.is_file():
        try:
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            if saved.get("signature") == expected_sig:
                _install_runtime_patch(venv_dir)
                _verify_profile(py, spec, env)
                print(f"[{name}] 环境已就绪：{py}", flush=True)
                return py
        except Exception:
            pass

    if venv_dir.exists():
        shutil.rmtree(venv_dir)
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(venv_dir)],
        check=True,
        env=env,
    )
    _install_runtime_patch(venv_dir)

    with tempfile.TemporaryDirectory(prefix=f"ha-rocm-{name}-", dir=env["TMPDIR"]) as stage_str:
        stage = Path(stage_str)
        pin_file = stage / "rocm-pin.txt"
        pin_file.write_text("\n".join(_rocm_pin_lines()) + "\n", encoding="utf-8")
        counter = [0]
        req_args: list[str] = []
        for rel in spec.get("requirements", []):
            filtered = _filter_requirement_file(ROOT / rel, stage, counter)
            if filtered.read_text(encoding="utf-8").strip():
                req_args.extend(["-r", str(filtered)])
        extra_pkgs = list(spec.get("extra_packages", []))
        if req_args or extra_pkgs:
            cmd = [str(py), "-m", "pip", "install", "-q", "-c", str(pin_file), *req_args, *extra_pkgs]
            print(f"[{name}] 正在通过清华源安装依赖（保留系统 ROCm PyTorch）...", flush=True)
            subprocess.run(cmd, check=True, env=env)
        for pkg in spec.get("extra_no_deps", []):
            subprocess.run([str(py), "-m", "pip", "install", "-q", "--no-deps", pkg], check=True, env=env)

    info = _verify_profile(py, spec, env)
    receipt.write_text(
        json.dumps({"profile": name, "signature": expected_sig, "check": info}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[{name}] 安装并校验通过：{py}", flush=True)
    return py


def _verify_profile(py: Path, spec: dict, env: dict[str, str]) -> dict:
    check_code = """
import importlib, json, platform, sys
import rocm_runtime_patch as _rp
spec = json.loads(sys.argv[1])
for mod in spec["imports"]:
    importlib.import_module(mod)
out = {"python": platform.python_version(), "runtime_patch": getattr(_rp, "__file__", None)}
if spec.get("gpu") or "torch" in spec["imports"]:
    import torch
    out["torch"] = torch.__version__
    out["hip"] = getattr(torch.version, "hip", None)
    out["gpu_available"] = bool(torch.cuda.is_available())
    if spec.get("gpu") and not out["gpu_available"]:
        raise RuntimeError("该实验需要 ROCm GPU，但 torch.cuda.is_available() 为 False")
    if out["gpu_available"]:
        out["device"] = torch.cuda.get_device_name(0)
print(json.dumps(out, ensure_ascii=False))
"""
    res = subprocess.run([str(py), "-c", check_code, json.dumps(spec)], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"环境校验失败：\n{(res.stdout + res.stderr)[-2000:]}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def _index_mounted_models() -> dict[str, list[Path]]:
    """Index candidate files inside read-only /models mount by basename for fast SHA-256 matching."""
    by_name: dict[str, list[Path]] = {}
    if not MOUNTED_MODELS.is_dir():
        return by_name
    for root_dir, _dirs, files in os.walk(MOUNTED_MODELS):
        for fname in files:
            by_name.setdefault(fname, []).append(Path(root_dir) / fname)
    return by_name


def _try_symlink_from_mount(files: dict[str, str], output_dir: Path, mount_index: dict[str, list[Path]], digest_fn) -> int:
    linked = 0
    if not mount_index:
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    for rel_name, expected_sha in files.items():
        target = (output_dir / rel_name).resolve()
        if target.is_file() and digest_fn(target) == expected_sha:
            continue
        candidates = mount_index.get(Path(rel_name).name, [])
        for cand in candidates:
            try:
                if cand.is_file() and digest_fn(cand) == expected_sha:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists() or target.is_symlink():
                        target.unlink()
                    target.symlink_to(cand.resolve())
                    linked += 1
                    print(f"已从 /models 挂载卷零拷贝软链：{rel_name} -> {cand}", flush=True)
                    break
            except OSError:
                continue
    return linked


def ensure_materials() -> None:
    inherit_container_env()
    sys.path.insert(0, str(ROOT / "code"))
    import materials as resource_module
    from model_assets import digest, download_modelscope, require_space

    try:
        resource_module.verify()
        return
    except (ValueError, FileNotFoundError):
        pass

    name = "how-agentic-resources-2026.12.03-r2.zip"
    revision = "4557d3ccbb9b040d0106f33f9abb961c8a4b9298"
    expected = "59453abb30f8259b4af6988f49b5298c3097341f0131a0c1711bab39a9a25e13"
    cache = default_data_dir() / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / name

    mount_idx = _index_mounted_models()
    _try_symlink_from_mount({name: expected}, cache, mount_idx, digest)
    if not (archive.is_file() and digest(archive) == expected):
        download_modelscope("jjyaoao/how-agentic-resources", {name: expected}, cache, revision=revision, repo_type="dataset")

    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp).resolve()
        with zipfile.ZipFile(archive) as zf:
            unpacked = sum(entry.file_size for entry in zf.infolist())
            require_space(ROOT, unpacked + 512 * 1024**2)
            for entry in zf.infolist():
                if not (stage / entry.filename).resolve().is_relative_to(stage):
                    raise ValueError("资源包含有无效路径。")
            zf.extractall(stage)
        shutil.copytree(stage / "resources", ROOT / "resources", dirs_exist_ok=True)
    resource_module.verify()
    if archive.is_file() and not archive.is_symlink():
        archive.unlink()


def download_models(kind: str) -> dict[str, str]:
    inherit_container_env()
    sys.path.insert(0, str(ROOT / "code"))
    from model_assets import digest, download_modelscope

    data = default_data_dir()
    target_root = data / "models"
    mount_idx = _index_mounted_models()
    outputs: dict[str, str] = {}

    if kind == "food-training":
        sys.path.insert(0, str(ROOT / "code/chapter09/shared"))
        from modelscope_assets import jobs as food_jobs

        ch09_root = data / "chapter09"
        for filename, folder in [("models.json", "models"), ("data.json", "data")]:
            entries = json.loads((ROOT / "code/chapter09/shared/manifests" / filename).read_text(encoding="utf-8"))
            for job in food_jobs(entries, ch09_root / folder):
                _try_symlink_from_mount(job["files"], Path(job["output"]), mount_idx, digest)
                download_modelscope(**job)
        outputs["chapter09_resources"] = str(ch09_root)
        return outputs

    if kind == "food-policy":
        from urllib.parse import unquote, urlparse

        manifest = json.loads((ROOT / "code/chapter09/shared/manifests/policy.json").read_text(encoding="utf-8"))
        files = {}
        for item in manifest:
            parts = unquote(urlparse(item["url"]).path).split("/resolve/", 1)
            files[parts[1].split("/", 1)[1]] = item["sha256"]
        out = target_root / "food-policy"
        _try_symlink_from_mount(files, out, mount_idx, digest)
        download_modelscope(
            repo="jjyaoao/how-agentic-food-shop-smolvla",
            files=files,
            output=out,
            sizes={item["path"]: item["bytes"] for item in manifest},
        )
        outputs["food_policy"] = str(out)
        return outputs

    key = "returns" if kind == "writer" else kind
    bases = json.loads((ROOT / "code/chapter08/shared/training/models.required.json").read_text(encoding="utf-8"))
    base_name = "qwen2.5-1.5b" if key == "calculator" else "qwen3-4b"
    mirrors = json.loads((ROOT / "code/base_model_mirrors.json").read_text(encoding="utf-8"))
    mirror = mirrors[bases[key]["repo"]]
    base_out = target_root / base_name
    _try_symlink_from_mount(mirror["files"], base_out, mount_idx, digest)
    download_modelscope(bases[key]["repo"], mirror["files"], base_out, revision=mirror["revision"])
    outputs["base_model"] = str(base_out)

    if kind == "writer":
        spec = json.loads((ROOT / "code/chapter05/5-5_memory_writer/trained_model.json").read_text(encoding="utf-8"))
    else:
        spec = json.loads((ROOT / "code/chapter08/shared/trained_models.json").read_text(encoding="utf-8"))[kind]
    trained_out = target_root / kind
    _try_symlink_from_mount(spec["files"], trained_out, mount_idx, digest)
    download_modelscope(spec["repo"], spec["files"], trained_out)
    outputs["trained_model"] = str(trained_out)
    print(json.dumps(outputs, ensure_ascii=False, indent=2), flush=True)
    return outputs


def configure_token_factory(model_id: str, from_env: bool) -> Path:
    sys.path.insert(0, str(AUTODL))
    import api_config

    cfg_path = api_config.DEFAULT
    data = api_config.read_config(cfg_path)
    if from_env:
        key = os.environ.get("RADEON_API_KEY", "").strip()
        if not key:
            raise ValueError("未检测到环境变量 RADEON_API_KEY（以 rc- 开头）。")
    else:
        key = getpass.getpass("粘贴 Radeon Cloud Token Factory 密钥 (rc-...)：").strip()
    if not key:
        raise ValueError("API 密钥不能为空。")
    data["model"] = {
        "base_url": TOKEN_FACTORY_BASE_URL,
        "model_id": model_id,
        "api_key": key,
    }
    api_config.validate_model(data["model"])
    api_config.write_config(cfg_path, data)
    print(f"已配置 Radeon Cloud Token Factory -> {cfg_path} (model={model_id})", flush=True)
    return cfg_path


def run_profile(profile: str, use_api: bool, command: list[str]) -> int:
    specs = rocm_profiles()
    if profile not in specs:
        raise ValueError(f"未知环境名：{profile}")
    spec = specs[profile]
    py = install_profile(profile)
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise ValueError("请在 -- 之后填写要执行的命令。")
    if command[0] in ("python", "python3"):
        command = command[1:]
        exec_cmd = [str(py), *command]
    else:
        exec_cmd = command

    env = runtime_env(py.parent.parent)
    if profile in TIKTOKEN_PROFILES:
        try:
            ensure_tiktoken_cache(Path(env["TIKTOKEN_CACHE_DIR"]))
        except Exception as exc:
            # 准备不了只影响用到 tiktoken 的那几步，不能让 run 本身失败（截断的响应、格式不对的 JSON 等都可能出现）；
            # KeyboardInterrupt 不是 Exception，照样传出去。
            print(
                f"未能准备 tiktoken 的 cl100k_base 编码缓存（{type(exc).__name__}: {exc}）；"
                "用到 tiktoken 的步骤会因出网代理拦截而失败。",
                flush=True,
            )
    if use_api:
        sys.path.insert(0, str(AUTODL))
        import api_config

        creds = api_config.child_environment(api_config.read_config(api_config.DEFAULT))
        env.update(creds)
    if profile == "ch01" and _fill_tavily_placeholder(env, ROOT / spec["cwd"] / ".env"):
        print(
            f"未配置 TAVILY_API_KEY，已临时填入占位值 {TAVILY_PLACEHOLDER}：实验台的出网代理拦截 Tavily，"
            "第 1 章的搜索会失败，回答只能依据本地资料，不会附上可靠的来源链接，其余流程照常。",
            flush=True,
        )
    return subprocess.call(exec_cmd, cwd=ROOT / spec["cwd"], env=env)


def _dotenv_has_value(dotenv: Path, name: str) -> bool:
    """粗略读一下 .env 里有没有给 name 填非空值（只认 NAME=值 / export NAME=值 这种写法）。"""
    try:
        lines = dotenv.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return False
    for line in lines:
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        if sep and key.strip() == name:
            value = value.split(" #", 1)[0].strip().strip("'\"")
            if value:
                return True
    return False


def _fill_tavily_placeholder(env: dict[str, str], dotenv: Path) -> bool:
    """第 1 章缺 TAVILY_API_KEY 会直接退出（code/chapter01/travel_assistant/main.py 的 load_config）。

    实验台上 Tavily 被拦，学习者一般没有这把密钥，这里补一个占位值让程序能跑下去。
    已经有值时不动；code/chapter01/.env 里填了也不动：main.py 用 load_dotenv 读 .env，
    它不覆盖已有的环境变量，补了占位值反而会盖掉 .env 里的真密钥。返回是否补了占位值。
    """
    if env.get("TAVILY_API_KEY", "").strip() or _dotenv_has_value(dotenv, "TAVILY_API_KEY"):
        return False
    env["TAVILY_API_KEY"] = TAVILY_PLACEHOLDER
    return True


def _gpt2_byte_decoder() -> dict[str, int]:
    """GPT-2 字节级 BPE 把每个字节映射成一个可打印字符，这里是它的反向表。"""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    chars = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(printable, chars)}


def tiktoken_bpe_from_vocab(vocab: dict[str, int], ranks: int = TIKTOKEN_CL100K_RANKS) -> bytes:
    """把 Hugging Face 字节级 vocab.json 还原成 tiktoken 的编码文件：每行“base64(词元字节) 序号”，按序号排列，不含特殊词元。"""
    import base64

    # 下载回来的内容不一定是期望的格式（例如服务端返回 {"Code": ..., "Message": ...} 或数组），统一报 ValueError。
    if not isinstance(vocab, dict):
        raise ValueError(f"词表应为 JSON 对象，实际是 {type(vocab).__name__}")
    if not all(isinstance(t, str) and isinstance(r, int) and not isinstance(r, bool) for t, r in vocab.items()):
        raise ValueError("词表的每一项应为“词元字符串: 整数序号”")
    byte_of = _gpt2_byte_decoder()
    rows = sorted((rank, token) for token, rank in vocab.items() if rank < ranks)
    try:
        return b"".join(base64.b64encode(bytes(byte_of[ch] for ch in token)) + b" %d\n" % rank for rank, token in rows)
    except KeyError as exc:
        raise ValueError(f"词表里有不属于字节级 BPE 的字符：{exc}") from None


def ensure_tiktoken_cache(cache_dir: Path, vocab_url: str = TIKTOKEN_CL100K_VOCAB,
                          expected_sha256: str = TIKTOKEN_CL100K_SHA256) -> Path:
    """确保 tiktoken 能从缓存读到 cl100k_base（缓存文件名是原下载地址的 SHA-1，与 tiktoken.load.read_file_cached 一致）。"""
    import urllib.request

    target = cache_dir / hashlib.sha1(TIKTOKEN_CL100K_URL.encode()).hexdigest()
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected_sha256:
        return target
    with urllib.request.urlopen(vocab_url, timeout=TIKTOKEN_DOWNLOAD_TIMEOUT) as response:
        data = tiktoken_bpe_from_vocab(json.loads(response.read()))
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"由 {vocab_url} 重建的编码文件与 tiktoken 记录的 SHA-256 不一致")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    return target


def doctor() -> dict:
    inherit_container_env()
    import torch

    gpu_info: dict = {"available": bool(torch.cuda.is_available())}
    if gpu_info["available"]:
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            name=props.name,
            arch=getattr(props, "gcnArchName", None),
            vram_gib=round(props.total_memory / 1024**3, 2),
            bf16_native=bool(torch.cuda.is_bf16_supported(including_emulation=False)),
        )
    disks = {}
    for label, p in [("rootfs_/", Path("/")), ("workspace", Path("/workspace")), ("tmp", Path("/tmp"))]:
        if p.exists():
            u = shutil.disk_usage(p)
            disks[label] = {"total_gib": round(u.total / 1024**3, 2), "free_gib": round(u.free / 1024**3, 2)}
    mounted = sorted(p.name for p in MOUNTED_MODELS.iterdir()) if MOUNTED_MODELS.is_dir() else []
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "rocm_hip": getattr(torch.version, "hip", None),
        "gpu": gpu_info,
        "disks": disks,
        "data_dir": str(default_data_dir()),
        "envs_dir": str(default_envs_dir()),
        "models_mount_present": MOUNTED_MODELS.is_dir(),
        "models_mount_entries": mounted[:20],
        "rc_tunnel_installer": Path("/run/secrets/frp-self-service/install").is_file(),
        "token_factory_configured": (Path.home() / ".config/how-agentic/api.json").is_file(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def _tunnel_state_dir() -> Path:
    return default_data_dir() / "tunnel"


def _port_accepts(port: int) -> bool:
    """127.0.0.1:<port> 上有没有程序在监听。"""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if os.name != "nt":
            # 和代理（HTTPServer 默认开 SO_REUSEADDR）的绑定方式一致：刚停掉的代理留下的
            # TIME_WAIT 连接不算占用，真有程序在监听时照样绑不上。Windows 上这个选项允许
            # 抢占正在监听的端口，所以不开。
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _default_proxy_port(app_port: int) -> int:
    """默认用"应用端口 + 10000"（18770 -> 28770），好认；超出范围或被占用时让系统挑一个空闲端口。"""
    candidate = app_port + 10000
    if candidate < 65536 and _port_is_free(candidate):
        return candidate
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _process_running(pid: int) -> bool:
    """进程还在运行（不是僵尸）。按 /proc/<pid>/stat 的状态字段判断。

    不能用 cmdline 变空来判断已退出：进程退出时内核先释放内存（cmdline 随之变空）、后关文件
    描述符，那一刻监听端口还开着。变成僵尸（Z）时文件描述符一定已经关了。
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    # 格式是 "pid (进程名) 状态 ..."，进程名里可能有空格和括号，从最后一个 ')' 往后取。
    fields = stat.rpartition(")")[2].split()
    return bool(fields) and fields[0] not in ("Z", "X", "x")


def _is_tunnel_proxy_process(pid: int) -> bool:
    """确认这个 PID 是还在运行的、我们起的代理（按 /proc/<pid>/cmdline 认）。

    状态文件可能留在持久化的 /workspace 里，实例重启后 PID 会被别的进程复用，不能只凭 PID
    就去杀进程。没有 /proc（不是 Linux）时一律当作不是，宁可不杀。
    """
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return TUNNEL_PROXY_SCRIPT.name.encode() in cmdline and _process_running(pid)


def _wait_process_exit(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while _process_running(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _read_proxy_state() -> dict | None:
    """读 --as-local 的状态文件：没有文件返回 None；读不了、不是 JSON 对象时返回空 dict。"""
    state_file = _tunnel_state_dir() / "proxy.json"
    if not state_file.is_file():
        return None
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def stop_tunnel_proxy(quiet: bool = False) -> bool:
    """停掉 --as-local 在后台起的代理；返回是否真的停了一个。"""
    state_file = _tunnel_state_dir() / "proxy.json"
    state = _read_proxy_state()
    if state is None:
        if not quiet:
            print("没有在后台运行的本机代理。", flush=True)
        return False
    pid = state.get("pid")
    stopped = False
    if isinstance(pid, int) and _is_tunnel_proxy_process(pid):
        try:
            os.kill(pid, signal.SIGTERM)
            if not _wait_process_exit(pid, 3):
                os.kill(pid, signal.SIGKILL)
                _wait_process_exit(pid, 2)
        except ProcessLookupError:
            pass
        stopped = True
        print(
            f"已停止本机代理（PID {pid}，127.0.0.1:{state.get('proxy_port')} -> 127.0.0.1:{state.get('app_port')}）。",
            flush=True,
        )
    elif not quiet:
        print("本机代理已经不在运行，清理状态文件。", flush=True)
    state_file.unlink(missing_ok=True)
    return stopped


def _running_proxy_state() -> dict | None:
    """状态文件里记的代理还在运行就返回状态；记的代理已经不在了，顺手清掉状态文件。"""
    state = _read_proxy_state()
    if state is None:
        return None
    pid = state.get("pid")
    if isinstance(pid, int) and _is_tunnel_proxy_process(pid):
        return state
    (_tunnel_state_dir() / "proxy.json").unlink(missing_ok=True)
    return None


def start_tunnel_proxy(app_port: int, proxy_port: int | None = None) -> int:
    """在后台起本机代理（脱离当前终端，关掉终端也照常运行），返回代理端口。

    已有 --as-local 代理在运行时直接报错，不动它：旧隧道可能还指着这个代理，这里不知道隧道的状态。
    要换掉旧代理（切换应用、隧道已经不在）由 setup_tunnel 按 rc-tunnel status 判断后先停掉再调用。
    """
    if not 0 < app_port < 65536:
        raise ValueError(f"应用端口无效：{app_port}")
    running = _running_proxy_state()
    if running is not None:
        raise RuntimeError(
            f"已有 --as-local 代理在运行（127.0.0.1:{running.get('proxy_port')} -> "
            f"127.0.0.1:{running.get('app_port')}，PID {running.get('pid')}）。"
            "先执行 python3 deployment/amd/radeon_setup.py tunnel --stop 再开新的隧道。"
        )
    if proxy_port is None:
        proxy_port = _default_proxy_port(app_port)
    if not 0 < proxy_port < 65536 or proxy_port == app_port:
        raise ValueError(f"代理端口无效：{proxy_port}（不能和应用端口相同）")
    if not _port_is_free(proxy_port):
        raise ValueError(f"本机端口 {proxy_port} 已被占用，请用 --proxy-port 换一个。")
    if not _port_accepts(app_port):
        print(f"提醒：127.0.0.1:{app_port} 上还没有程序在监听。代理照常启动，等应用起来后即可访问。", flush=True)

    state_dir = _tunnel_state_dir()
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / "proxy.json"
    log_path = state_dir / "proxy.log"
    with log_path.open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, str(TUNNEL_PROXY_SCRIPT), "--target-port", str(app_port), "--listen-port", str(proxy_port)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    try:
        # 一起来就记下 PID：等它就绪的这几秒里被 Ctrl+C 打断，也不会留下 tunnel --stop 找不到的代理。
        state_file.write_text(
            json.dumps({"pid": proc.pid, "app_port": app_port, "proxy_port": proxy_port, "log": str(log_path)}),
            encoding="utf-8",
        )
        deadline = time.monotonic() + 10
        while not _port_accepts(proxy_port):
            if proc.poll() is not None or time.monotonic() > deadline:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                raise RuntimeError(f"本机代理没能启动（日志 {log_path}）：\n{tail}")
            time.sleep(0.1)
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                pass
        state_file.unlink(missing_ok=True)
        raise
    print(
        f"本机代理已在后台运行：127.0.0.1:{proxy_port} -> 127.0.0.1:{app_port}"
        f"（Host、Origin 改成本机地址后转发；PID {proc.pid}，日志 {log_path}）",
        flush=True,
    )
    return proxy_port


def setup_tunnel(port: int | None, as_local: bool = False, proxy_port: int | None = None, stop: bool = False) -> int:
    inherit_container_env()
    rc_bin = Path.home() / ".local/bin/rc-tunnel"
    if stop:
        stop_tunnel_proxy()
        if not rc_bin.is_file():
            print("未安装 rc-tunnel，没有需要停止的隧道。", flush=True)
            return 0
        return subprocess.call([str(rc_bin), "stop"])
    if port is None and (as_local or proxy_port is not None):
        raise ValueError("--as-local 需要同时写应用端口，例如：tunnel 18770 --as-local")
    if proxy_port is not None and not as_local:
        raise ValueError("--proxy-port 只和 --as-local 一起用。")
    installer = Path("/run/secrets/frp-self-service/install")
    if not rc_bin.is_file():
        if not installer.is_file():
            raise RuntimeError("当前容器未发现 /run/secrets/frp-self-service/install，请在 Radeon Cloud Notebook 实例内运行。")
        # Ensure a real curl wrapper exists if /usr/bin/curl is absent
        env = os.environ.copy()
        if shutil.which("curl") == "/opt/amd-oneclick-runtime/bin/curl" and not Path("/usr/bin/curl").is_file():
            # Download rc-tunnel directly with Python ssl using RC_TUNNEL_CA_FILE
            _install_rc_tunnel_via_python(rc_bin)
        else:
            subprocess.run(["sh", str(installer)], check=True, env=env)
    print(f"rc-tunnel 已就绪：{rc_bin}", flush=True)
    if port is None:
        return subprocess.call([str(rc_bin), "--help"])
    if not as_local:
        code = subprocess.call([str(rc_bin), "expose", "--port", str(port)])
        if code != 0:
            _print_expose_failure_hint()
        return code

    if not 0 < port < 65536:
        raise ValueError(f"应用端口无效：{port}")
    # 已有隧道时先判断，不能先动代理：rc-tunnel 会拒绝第二个隧道，先停旧代理会让正在用的隧道失效。
    status = _rc_tunnel_status(rc_bin)
    if status["running"]:
        current = _read_proxy_state() or {}
        current_port = current.get("proxy_port")
        if isinstance(current_port, int) and status["local_port"] == current_port and proxy_port in (None, current_port):
            # 隧道指向的就是上一次的本机代理：只把代理换到新的应用端口，公网地址不变，也不进入域名隔离期。
            _retarget_tunnel_proxy(port, current)
            print(f"隧道 {status['url']} 已切到 127.0.0.1:{port}，公网地址不变。", flush=True)
            _print_tunnel_warning()
            return 0
        print(
            f"已有隧道在运行（{status['url']} -> 127.0.0.1:{status['local_port']}），没有改动。"
            "先执行 python3 deployment/amd/radeon_setup.py tunnel --stop 再重试。",
            file=sys.stderr,
            flush=True,
        )
        return 1
    if status["running"] is False:
        # rc-tunnel 明确说没有隧道：上一次 --as-local 留下的代理已经没用了，先收掉再起新的。
        # 判断不了隧道状态（running 为 None）时不动它，start_tunnel_proxy 发现代理还在会报错、提示先 tunnel --stop。
        stop_tunnel_proxy(quiet=True)
    expose_port = start_tunnel_proxy(port, proxy_port)
    # 提醒放在 expose 之前：rc-tunnel 万一占着前台不返回，用隧道期间也看得到。
    _print_tunnel_warning()
    try:
        code = subprocess.call([str(rc_bin), "expose", "--port", str(expose_port)])
    except KeyboardInterrupt:
        stop_tunnel_proxy(quiet=True)
        raise
    if code != 0:
        stop_tunnel_proxy(quiet=True)
        print("已停掉刚启动的本机代理。", file=sys.stderr, flush=True)
        _print_expose_failure_hint()
    return code


def _retarget_tunnel_proxy(app_port: int, current: dict) -> int:
    """把隧道正在用的本机代理换到新的应用端口：停掉旧代理，在同一个代理端口上起新代理。

    start_tunnel_proxy 自己会收回没起来的新代理、清掉状态文件，不会留下孤儿进程。新代理没起来时
    （Ctrl+C 除外）再在同一端口把原来的目标起回来，免得隧道指向一个没人监听的端口。
    """
    proxy_port = current["proxy_port"]
    old_app = current.get("app_port")
    stop_tunnel_proxy(quiet=True)
    try:
        return start_tunnel_proxy(app_port, proxy_port)
    except KeyboardInterrupt:
        print("已取消切换，本机代理已停掉；重新执行这条命令，或先 tunnel --stop 再重开。", file=sys.stderr, flush=True)
        raise
    except Exception:
        restored = False
        if isinstance(old_app, int) and old_app != app_port:
            try:
                start_tunnel_proxy(old_app, proxy_port)
                restored = True
                print(f"没能把代理切到 127.0.0.1:{app_port}，已恢复到原来的 127.0.0.1:{old_app}。", file=sys.stderr, flush=True)
            except Exception:
                pass
        if not restored:
            # 包括状态文件里没记原来的应用端口、原来就是同一个端口而没法恢复的情况。
            print(
                "本机代理没能起来，隧道暂时打不开；先执行 "
                "python3 deployment/amd/radeon_setup.py tunnel --stop 再重开。",
                file=sys.stderr,
                flush=True,
            )
        raise


def _print_tunnel_warning() -> None:
    print(
        "注意：经本机代理访问时，应用的本机来源检查不再起作用，拿到隧道地址的人都能像在本机一样操作这个应用"
        "（小镇、片场没有访问口令）。隧道地址不要外传；用完执行 "
        "python3 deployment/amd/radeon_setup.py tunnel --stop（同时停掉隧道和代理）。",
        flush=True,
    )


def _rc_tunnel_status(rc_bin: Path) -> dict:
    """解析 rc-tunnel status 的 URL、Local port、FRPC running 三项。

    实验台上实测（rc-tunnel 0.3.0）：有隧道时输出 URL、Status、Local port、FRPC running、FRPC PID 几行；
    没有隧道时输出 ``rc-tunnel: no active tunnel``、退出码 1。running 为 True / False 是认得出的结果；
    认不出的输出（命令失败、格式变了）时为 None，调用方按"判断不了"处理，不去动现有的代理。
    stdout、stderr 合在一起看：那句"没有隧道"可能打在 stderr 上。
    """
    try:
        res = subprocess.run([str(rc_bin), "status"], capture_output=True, text=True, timeout=30)
        out = (getattr(res, "stdout", "") or "") + "\n" + (getattr(res, "stderr", "") or "")
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    info = {}
    for line in out.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            info[key.strip().lower()] = value.strip()
    flag = info.get("frpc running", "").lower()
    if flag == "true":
        running = True
    elif flag == "false" or "no active tunnel" in out.lower():
        running = False
    else:
        running = None
    local = info.get("local port", "")
    return {
        "running": running,
        "local_port": int(local) if local.isdigit() else None,
        "url": info.get("url", ""),
    }


def _print_expose_failure_hint() -> None:
    # 不要只照 rc-tunnel 的提示执行 rc-tunnel stop：--as-local 开过隧道时，那样会把本机代理留在后台。
    print(
        "rc-tunnel 没能开启隧道。如果提示已有隧道在运行，先执行 "
        "python3 deployment/amd/radeon_setup.py tunnel --stop 再重试（会同时停掉 --as-local 留在后台的本机代理）。",
        file=sys.stderr,
        flush=True,
    )


def _install_rc_tunnel_via_python(rc_bin: Path) -> None:
    import ssl
    import urllib.request

    broker = os.environ.get("FRP_BROKER_URL", "")
    tls_host = os.environ.get("FRP_BROKER_TLS_SERVER_NAME", "")
    ca_file = os.environ.get("RC_TUNNEL_CA_FILE", "/var/run/secrets/frp-self-service/ca.crt")
    if not broker or not tls_host or not Path(ca_file).is_file():
        raise RuntimeError("缺少 FRP_BROKER_URL / CA 证书，请在 JupyterLab Terminal 内执行或重建实例。")
    ctx = ssl.create_default_context(cafile=ca_file)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=ctx))
    real_dir = Path.home() / ".local/lib/rc-tunnel"
    real_dir.mkdir(parents=True, exist_ok=True)
    real_bin = real_dir / "rc-tunnel"
    req = urllib.request.Request(f"{broker.rstrip('/')}/downloads/rc-tunnel-linux-amd64", headers={"Host": tls_host})
    with opener.open(req, timeout=30) as resp, real_bin.open("wb") as out:
        shutil.copyfileobj(resp, out)
    real_bin.chmod(0o755)
    rc_bin.parent.mkdir(parents=True, exist_ok=True)
    rc_bin.write_text(
        "#!/bin/sh\nunset http_proxy HTTP_PROXY https_proxy HTTPS_PROXY all_proxy ALL_PROXY\n"
        f'exec "{real_bin}" "$@"\n',
        encoding="utf-8",
    )
    rc_bin.chmod(0o755)


_GPU_EXPERIMENT_REQUIREMENTS = {
    "writer": {
        "label": "实验 5-5：Feya 记忆整理微调与推理 (Qwen3-4B LoRA SFT)",
        "min_vram_gib": 24.0,
        "min_ram_gib": 32.0,
        "min_disk_gib": 25.0,
        "rocm_supported": True,
    },
    "food": {
        "label": "实验 9-2：SmolVLA 具身策略训练与导出",
        "min_vram_gib": 16.0,
        "min_ram_gib": 32.0,
        "min_disk_gib": 25.0,
        "rocm_supported": True,
    },
    "calculator": {
        "label": "实验 8-1：计算器 GRPO 在线强化学习训练 (verl + vLLM)",
        "min_vram_gib": 52.3,
        "min_ram_gib": 120.0,
        "min_disk_gib": 93.0,
        "rocm_supported": False,
        "fallback": "当前单卡容器规格不满足该全参数在线 RL 训练的显存/内存/存储要求；请改跑 8-2/8-4 环境实验或使用 ch08-eval 评测已训练策略。",
    },
    "gigpo": {
        "label": "实验 8-3：退货 GiGPO 在线强化学习训练 (verl-agent + vLLM + FlashAttention)",
        "min_vram_gib": 84.0,
        "min_ram_gib": 150.0,
        "min_disk_gib": 230.0,
        "rocm_supported": False,
        "fallback": "当前单卡容器规格不满足该全参数在线 RL 训练的显存(84GiB)/内存(150GiB)/检查点存储(250GB)要求；请改跑 8-2/8-4 环境实验或使用 ch08-eval 评测已训练策略。",
    },
}


def _cgroup_ram_gib() -> float:
    cg = Path("/sys/fs/cgroup/memory.max")
    if cg.is_file():
        raw = cg.read_text(encoding="utf-8").strip()
        if raw.isdigit():
            return round(int(raw) / 1024**3, 2)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / 1024**2, 2)
    return 0.0


def check_gpu_limits(name: str) -> dict:
    inherit_container_env()
    import torch

    req = _GPU_EXPERIMENT_REQUIREMENTS[name]
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 ROCm GPU，请先确认实例规格并执行 amd-smi 检查。")
    props = torch.cuda.get_device_properties(0)
    vram_gib = round(props.total_memory / 1024**3, 2)
    ram_gib = _cgroup_ram_gib()
    data_dir = default_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    disk_gib = round(shutil.disk_usage(data_dir).free / 1024**3, 2)

    reasons = []
    if vram_gib < req["min_vram_gib"]:
        reasons.append(f"显存不足（当前 {vram_gib} GiB < 所需 {req['min_vram_gib']} GiB）")
    if ram_gib < req["min_ram_gib"]:
        reasons.append(f"容器内存上限不足（当前 {ram_gib} GiB < 所需 {req['min_ram_gib']} GiB）")
    if disk_gib < req["min_disk_gib"]:
        reasons.append(f"工作区可用存储不足（当前 {disk_gib} GiB < 所需 {req['min_disk_gib']} GiB）")
    if not req["rocm_supported"]:
        reasons.append("上游 verl/vLLM/FlashAttention 训练栈绑定 CUDA cu128/cu130")

    report = {
        "experiment": name,
        "label": req["label"],
        "device": props.name,
        "vram_gib": vram_gib,
        "container_ram_gib": ram_gib,
        "free_disk_gib": disk_gib,
        "supported": len(reasons) == 0,
        "reasons": reasons,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if reasons:
        hint = req.get("fallback") or "请清理或挂载更大容量的持久化 /workspace 后重试。"
        raise RuntimeError(f"容器资源限制拦截 [{name}]：{'；'.join(reasons)}。{hint}")
    return report

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor", help="检查 ROCm 显卡、磁盘、/models 挂载与 Token Factory 状态")
    sub.add_parser("list", help="列出全部支持的环境配置")
    sub.add_parser("materials", help="校验或从 /models / ModelScope 准备共用 resources 材料包")

    inst = sub.add_parser("install", help="创建隔离环境并注入 ROCm / Token Factory 兼容补丁")
    inst.add_argument("profiles", nargs="+", choices=list(rocm_profiles()))

    mdl = sub.add_parser("models", help="优先从 /models 软链、否则从 ModelScope 下载实验模型与数据")
    mdl.add_argument("name", choices=["writer", "calculator", "returns", "food-policy", "food-training"])

    chk = sub.add_parser("check-gpu", help="检查当前容器显存、内存与存储是否满足目标 GPU 实验要求")
    chk.add_argument("name", choices=list(_GPU_EXPERIMENT_REQUIREMENTS))

    tf = sub.add_parser("configure-token-factory", help="一键配置 Radeon Cloud Token Factory 在线模型接口")
    tf.add_argument("--model", default=DEFAULT_TF_MODEL, help=f"默认模型 ID（默认：{DEFAULT_TF_MODEL}）")
    tf.add_argument("--from-env", action="store_true", help="从环境变量 RADEON_API_KEY 读取密钥（适合 Notebook）")

    run = sub.add_parser("run", help="使用指定隔离环境运行章节命令")
    run.add_argument("--api", action="store_true", help="注入已保存的 Token Factory / 模型 API 环境变量")
    run.add_argument("profile", choices=list(rocm_profiles()))
    run.add_argument("command", nargs=argparse.REMAINDER)

    tun = sub.add_parser("tunnel", help="安装并启动 rc-tunnel 暴露本地 Web 项目端口（如 18770）")
    tun.add_argument("port", nargs="?", type=int, help="本地回环端口号，不填则显示 rc-tunnel 帮助")
    tun.add_argument(
        "--as-local",
        action="store_true",
        help="先在后台起本机反向代理，把请求的 Host、Origin 改成 127.0.0.1:<端口> 再转给应用，"
        "隧道暴露代理端口（第 6 章片场、第 7 章小镇需要；拿到隧道地址的人都能操作应用，别外传）。"
        "这种隧道开着时再执行只把代理换到新应用，公网地址不变",
    )
    tun.add_argument("--proxy-port", type=int, help="--as-local 时代理监听的本机端口（默认：应用端口 + 10000）")
    tun.add_argument("--stop", action="store_true", help="停止 rc-tunnel 隧道和 --as-local 起的本机代理（用完，或在 Feya 与片场、小镇之间切换前执行）")

    args = parser.parse_args()
    if args.action == "doctor":
        doctor()
    elif args.action == "list":
        for k, spec in rocm_profiles().items():
            tag = "ROCm GPU" if spec.get("gpu") else "CPU/API"
            print(f"{k:14s} [{tag:8s}] {spec['title']} ({spec['cwd']})")
    elif args.action == "materials":
        ensure_materials()
    elif args.action == "install":
        for name in args.profiles:
            install_profile(name)
    elif args.action == "models":
        download_models(args.name)
    elif args.action == "check-gpu":
        check_gpu_limits(args.name)
    elif args.action == "configure-token-factory":
        configure_token_factory(args.model, args.from_env)
    elif args.action == "run":
        return run_profile(args.profile, args.api, args.command)
    elif args.action == "tunnel":
        return setup_tunnel(args.port, as_local=args.as_local, proxy_port=args.proxy_port, stop=args.stop)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"执行未完成：{exc}", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        raise SystemExit(130)
