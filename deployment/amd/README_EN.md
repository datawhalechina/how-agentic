# AMD Radeon Cloud Compute & Model Guide

- **Sign Up / Log In**: <https://developer.amd.com.cn/login?source=91kadjjnI>
- **Radeon Cloud Console**: <https://developer.amd.com.cn/radeon/?source=91kadjjnI>
- **How-Agentic Public Template**: [Radeon Cloud Template · How-Agentic × AMD Radeon Cloud Quick-Start Lab](https://developer.amd.com.cn/radeon/templates/5843/preview?source=91kadjjnI)
- **中文指南**: [README.md](README.md)

If you do not have a local GPU or prefer a ready-to-run cloud environment, you can run **How-Agentic** on **AMD Radeon Cloud**. It provides **AMD Radeon PRO W7900D (48 GB VRAM, ROCm 10.1)** container instances alongside **Token Factory** (daily free online LLM/VLM API quota without launching a GPU instance). All ROCm environment isolation, Token Factory protocol shims, `/models` mount detection, and Chapter 9 video decoding adapters live under [`deployment/amd/`](README.md) with **zero modifications** to `code/`.

![How-Agentic × AMD Radeon Cloud 4-Step Workflow](../../docs/assets/amd/00-overall-workflow.svg)

<em>Figure 1 End-to-end 4-step workflow: register for 100 developer points → redeem & top up cloud compute credits → pick Token Factory API or the How-Agentic public template → run experiments & destroy the instance when finished.</em>

---

## 1. Registration & Credit Redemption

Your Radeon Cloud China account binds to the **AMD AI Developer Program China Portal**, and developer points convert to cloud credits via a voucher string:

![Three Credit Types & Two-Step Redemption Flow](../../docs/assets/amd/01-credits-flow.svg)

<em>Figure 2 Relationship and expiration rules across Portal Developer Points, Cloud Compute Credits, and daily free Token Factory quota (`pts`).</em>

### Step 1: Register & Claim 100 Developer Points

Scan the QR code below or open <https://developer.amd.com.cn/login?source=91kadjjnI> to sign in via phone/email verification code, password, or WeChat / ModelScope / CSDN / GitHub. New accounts receive **100 Developer Points** (= 100 single-GPU hours). Additional event `DP-` codes can be redeemed on the **[Points Supply Station](https://developer.amd.com.cn/points/devpoints?source=91kadjjnI)**.

![Scan QR Code to Log In](../../docs/assets/amd/screenshots/00-qr-login.png)

<em>Figure 3 Scan with WeChat or a browser to open the AMD AI Developer Program sign-in page.</em>

![AMD AI Developer Portal Login](../../docs/assets/amd/screenshots/01-login.png)

<em>Figure 4 Sign in with phone/email verification code or password, or one-click via WeChat / ModelScope / CSDN / GitHub.</em>

![Portal Home & Developer Points](../../docs/assets/amd/screenshots/02-portal-home.png)

<em>Figure 5 Your Developer Points balance appears on the portal home card; click "兑取算力 →" to generate a compute voucher.</em>

### Step 2: Convert Points to Cloud Credits (2 Steps)

1. **Generate a voucher string on the portal**: Visit **[Redeem Compute](https://developer.amd.com.cn/points/redeem?source=91kadjjnI)** (`1 point = 1 hour`, up to **20 points/day**) and click **立即兑换 (Redeem now)**. The page says the voucher arrives "within 5 minutes", but in practice it takes **about half an hour** before the redemption history entry shows **查看云算力券 (View cloud voucher)**; open it and copy the full voucher string (**valid for 30 days** before redemption). This step only generates the voucher: credits are **not** added to Radeon Cloud automatically, and your Radeon Cloud balance stays at 0 until you complete step 2.
2. **Redeem in Radeon Cloud**: Open **[Credits & Usage](https://developer.amd.com.cn/radeon/activity?source=91kadjjnI)** → **Redeem credits** → paste the full string (ignore the `RDN-` placeholder format) → **Redeem** (**valid for 90 days** once credited; `1 GPU · 16 vCPU · 55 GB` bills `1 credit/hour` rounded up per started hour).

![Portal Points Redemption Page](../../docs/assets/amd/screenshots/04-points-redeem.png)

<em>Figure 6 Generate and copy the full compute voucher string on the portal.</em>

![Radeon Cloud Credits & Usage Dialog](../../docs/assets/amd/screenshots/07-redeem-dialog.png)

<em>Figure 7 Paste the voucher string into Radeon Cloud's Redeem dialog to credit your GPU hours.</em>

---

## 2. Selecting a Template & Launching Your Environment

Each account runs at most **1 active instance** at a time. Choose your launch path below:

![Launch Path Decision Tree & Container Storage Boundaries](../../docs/assets/amd/02-launch-decision.svg)

<em>Figure 8 Choosing between free Token Factory API, 1-click Gallery Template, Custom Persistent `/workspace` + `/models` mount, and Exclusive Model API.</em>

- **Prerequisite for local terminal SSH**: Before launching an instance, add your `.pub` key under **[Settings](https://developer.amd.com.cn/radeon/settings?source=91kadjjnI) → SSH Keys**. Instances started without a saved SSH key do not enable `sshd`.
- **Option A (Recommended — Gallery Public Template)**: Open **[Gallery](https://developer.amd.com.cn/radeon/gallery?source=91kadjjnI)**, search **`How-Agentic`** (or **`Datawhale`**), and click **Launch**. In the launch dialog, **Auto-delete defaults to `2 days`** (up to 49 credits): change it to **`2h`** (up to 3 credits) for short labs and extend from the instance card if needed. Once `Ready`, click **Open JupyterLab** to enter [`deployment/amd/quickstart.ipynb`](quickstart.ipynb) directly. *(Note: Gallery launches use temporary storage by default—download checkpoints before destroying.)*
- **Option B (Multi-day Fine-Tuning — Custom Persistent `/workspace`)**: On the **[Console Home](https://developer.amd.com.cn/radeon/?source=91kadjjnI)**, toggle **Customize**, select **`PyTorch · Latest` (`ROCm 10.1.0 · Python 3.12 · PyTorch 2.14.0`)**, pick a resource pool marked **Available** (e.g. `HF`; a full pool will likely fail to launch), switch storage to **Persistent `/workspace`**, optionally mount a read-only `/models` volume, and choose the shortest **Auto-delete** timer (e.g. `2h`; options vary by pool).

![Radeon Cloud Custom Launch Options](../../docs/assets/amd/screenshots/09-launch-customize.png)

<em>Figure 9 Custom launch panel: select `PyTorch · Latest`, enable persistent `/workspace`, and optionally mount `/models`.</em>

![Ready Instance Card](../../docs/assets/amd/screenshots/20-instance-card.png)

<em>Figure 10 Instance control card with one-click JupyterLab access, SSH command, and Destroy button.</em>

---

## 3. Powering Course Chapters with Token Factory & Model API

Open **[TOKEN FACTORY](https://developer.amd.com.cn/radeon/tokenfactory?source=91kadjjnI)** to copy the endpoint `https://developer.amd.com.cn/radeon/api/v1` and your API key. **Every API key gets a free daily base quota** (resets at `00:00` Beijing time; base-tier quota and rate may vary with load). Turning on **Credit redemption** spends 1 credit on the first call each day, doubling that day's quota and allowing up to 30 requests/minute. The key works both inside Radeon Cloud containers and from your local machine (including Chapter 10 Docker sandboxes and Claude Code / OpenCode via `https://developer.amd.com.cn/radeon/api`).

![Token Factory API Key Panel](../../docs/assets/amd/screenshots/17-token-factory-top.png)

<em>Figure 11 Keep **Credit redemption** off for the free daily base tier; copy the endpoint and API key below to call 16 hosted LLMs and VLMs.</em>

Configure Token Factory once inside the container:

```bash
export RADEON_API_KEY="rc-your-key"
python3 deployment/amd/radeon_setup.py configure-token-factory --from-env --model Qwen4-35B-A3B
```

Programs launched through `radeon_setup.py run` load `rocm_runtime_patch.py`. It only handles Token Factory requests sent through `urllib` (`urlopen` and `build_opener(...).open(...)`, i.e. `OpenerDirector.open`) and httpx's `Client.request` (including `.post()` and friends). Lab 5-1 and the summary step of Lab 5-4 (`summary.py`) use the OpenAI SDK (httpx `Client.send`), and Chapter 6's `shared/transport.py` (6-1~6-4) uses `http.client` directly, so they are outside the patch. Lab 5-3's experiment and Lab 5-4's QA (`qa.py`) go through their own `transport.py` with `httpx.Client.post`, and A-MEM, Feya and Film Studio also use `httpx.Client.post`, so those are covered. The patch makes two adjustments:

- **Drops `null` reasoning fields**: Token Factory replies contain `"reasoning_content": null`, and it rejects that same field when an agent sends the reply back (HTTP 400 `ZodError`). The patch removes `reasoning_content` / `reasoning` from assistant messages when their value is `null`.
- **Turns thinking off by default**: `Qwen4-35B-A3B` thinks by default, which pushes Chapter 1's final answer past the program's 45-second read timeout. Chat requests without an explicit thinking switch get `chat_template_kwargs: {"enable_thinking": false}`; requests that already set one are left as they are. To keep the model's default thinking, set `HOW_AGENTIC_TF_KEEP_THINKING=1`, e.g. `HOW_AGENTIC_TF_KEEP_THINKING=1 python3 deployment/amd/radeon_setup.py run --api feya -- python app.py` (Feya sends no switch when its `"关闭深度思考"` (disable deep thinking) option is unchecked, so it needs this variable too). Experiments that compare thinking conditions need it as well, e.g. the Chapter 5 A-MEM extension's `json_output_adapter` (model default) and `nonthinking_adapter` (thinking explicitly off): without the variable, both conditions run with thinking off on Token Factory and the comparison is meaningless.

Need dedicated serving without base-tier rate limits for custom checkpoints (e.g., Chapter 5 LoRA or Chapter 8 RL models)? Switch **Deploy Type** on the console home to **Model API**, click **Custom model**, and fill in the model source and a `vllm serve` command (`1 credit/hour`).

---

## 4. Running Chapters & Platform Boundaries

![How-Agentic Chapter Support & Non-Invasive ROCm Architecture](../../docs/assets/amd/03-chapter-architecture.svg)

<em>Figure 12 Chapter-by-chapter execution map and `deployment/amd/` runtime shim architecture.</em>

### Chapter & Experiment Coverage

> ✅ Verified end-to-end on Radeon Cloud (`W7900D 48 GB · 55 GiB RAM · PyTorch · Latest ROCm 10.1`); ◐ Partial or hybrid cloud-local workflow; ⛔ Restricted inside single-GPU containers due to VRAM/RAM/storage quotas, missing desktop/Docker privileges, or outbound proxy filtering (`radeon_setup.py check-gpu` reports exact limits).

| Part / Chapter | Core Experiment / Topic | Token Factory API | W7900D Container (CPU/App) | W7900D Container (ROCm GPU) | Local Hybrid | Status |
| ---- | ---- | :----: | :----: | :----: | :----: | :----: |
| **Part I: Agent Fundamentals** | | | | | | |
| [Ch 1 Understanding Agents](../../docs/en/part01/chapter01.md) · [Code](../../code/chapter01/README.md) | Travel Assistant Agent Loop, execution & feedback | ✅ | ◐ | | ✅ | ✅ |
| [Ch 2 Tools and Execution](../../docs/en/part01/chapter02.md) · [Code](../../code/chapter02/README.md) | Harness, validation, local MCP, Skills, tool discovery | ✅ | ◐ | | ✅ | ✅ |
| [Ch 3 Understanding Context](../../docs/en/part01/chapter03.md) · [Code](../../code/chapter03/README.md) | 3-1 Tokenization, 3-2 Compaction, 3-3 KV Cache, 3-4 Prefix Cache | ✅ | ✅ | ✅ | | ✅ |
| [Ch 4 Knowledge and Memory](../../docs/en/part01/chapter04.md) · [Code](../../code/chapter04/README.md) | Local dense retrieval + reranking (RAG) & cross-session memory | ✅ | ✅ | ✅ | | ✅ |
| **Part II: System Design & Practice** | | | | | | |
| [Ch 5 Agent Memory](../../docs/en/part02/chapter05.md) · [Code](../../code/chapter05/README.md) | Feya Assistant (`rc-tunnel`), 5-1~5-4 labs, A-MEM extension | ✅ | ✅ | ✅ | | ✅ |
| [Ch 5 Lab 5-5](../../code/chapter05/5-5_memory_writer/README.md) | **Feya Memory Writer Fine-Tuning (`Qwen3-4B` LoRA SFT) & Local Eval** | ✅ | ✅ | ✅ | | ✅ |
| [Ch 6 Multi-Agent Collaboration](../../docs/en/part02/chapter06.md) · [Code](../../code/chapter06/README.md) | Gudang's Kitchen: orchestration, VLM review & static FFmpeg assembly | ✅ | ✅ | | ◐ | ✅ |
| [Ch 7 Self-Evolving Agents](../../docs/en/part02/chapter07.md) · [Code](../../code/chapter07/README.md) | Lantern Town (`rc-tunnel`) & 7-1~7-3 skill/program evolution | ✅ | ✅ | | | ✅ |
| [Ch 8 Labs 8-2 / 8-4 + Eval](../../code/chapter08/README.md) | Returns environment & **Base vs GRPO/GiGPO ROCm trajectory evaluation** | | ✅ | ✅ | | ✅ |
| [Ch 8 Labs 8-1 / 8-3 Online RL](../../code/chapter08/ENVIRONMENT.md) | **Full-param online `verl` GRPO / GiGPO** (needs 52–84 GiB VRAM, 150 GiB RAM, 100–250 GB disk) | | ⛔ | ⛔ | | ⛔ |
| [Ch 9 Lab 9-2](../../code/chapter09/autodl/README.md) | **Robot Snack Shop: SmolVLA VLA policy training, audit & export** | | ✅ | ✅ | ✅ | ✅ |
| [Ch 9 Labs 9-1 / 9-3 / Sim](../../code/chapter09/ENVIRONMENT.md) | Dual-arm SAPIEN Vulkan physics rendering & closed-loop control | | ⛔ | ⛔ | ✅ | ◐ |
| [Ch 10 Agent Infra](../../docs/en/part02/chapter10.md) · [Code](../../code/chapter10/README.md) | Sandboxed workbench (run Docker locally + free Token Factory API) | ✅ | ⛔ | | ✅ | ◐ |

```bash
# 1) Inspect W7900D ROCm GPU, container memory/disk quotas, and /models mounts
python3 deployment/amd/radeon_setup.py doctor
python3 deployment/amd/radeon_setup.py materials

# 2) Run Chapter 5-5 Qwen3-4B LoRA SFT & local inference eval on W7900D
python3 deployment/amd/radeon_setup.py check-gpu writer
python3 deployment/amd/radeon_setup.py install writer && python3 deployment/amd/radeon_setup.py models writer
python3 deployment/amd/radeon_setup.py run writer -- python run.py prepare
python3 deployment/amd/radeon_setup.py run writer -- python train.py --model /workspace/how-agentic-data/models/qwen3-4b --output /workspace/how-agentic-data/runs/writer-01 --batch-size 2 --accumulation 8

# 3) Run Chapter 9-2 SmolVLA training & policy export (O(1) PyAV video shim auto-applied)
python3 deployment/amd/radeon_setup.py check-gpu food
python3 deployment/amd/radeon_setup.py install food && python3 deployment/amd/radeon_setup.py models food-training
python3 deployment/amd/radeon_setup.py run food -- python shared/audit_data.py --root /workspace/how-agentic-data/chapter09/data --output /workspace/how-agentic-data/chapter09/prepared
python3 deployment/amd/radeon_setup.py run food -- python ../../deployment/amd/rocm_ch09_run.py --resources /workspace/how-agentic-data/chapter09 --output /workspace/how-agentic-data/chapter09/results/rocm-01 --run

# 4) Open a Web UI app via the built-in rc-tunnel (e.g. Lantern Town, port 18770)
#    Terminal 1: start the app
python3 deployment/amd/radeon_setup.py run --api town -- python app.py --port 18770 --data /workspace/how-agentic-data/town
#    Terminal 2: Film Studio (18766) and Lantern Town (18770) only accept local requests, so add --as-local
python3 deployment/amd/radeon_setup.py tunnel 18770 --as-local
#    Alternatively, Feya (8765) has its own access token and needs no --as-local:
#    python3 deployment/amd/radeon_setup.py tunnel 8765
```

Only one tunnel can run at a time. While an `--as-local` tunnel is up, rerunning `tunnel <port> --as-local` (e.g. `python3 deployment/amd/radeon_setup.py tunnel 18766 --as-local` to switch from Lantern Town to Film Studio) only retargets the proxy and keeps the same public URL. When you are done, or before switching to or from Feya, run `python3 deployment/amd/radeon_setup.py tunnel --stop`, which stops both the tunnel and the local proxy. After `tunnel --stop`, a new tunnel gets a new public URL (the stopped domain prefix enters a quarantine period), so copy the address again.

- Start Film Studio with `python3 deployment/amd/radeon_setup.py run --api film -- python app.py` (port 18766). Without a model configured it still serves `/showcase` with the sample film; to call Token Factory, copy a config as described in `code/chapter06/film_studio/API_SETUP.md`, set `llm.base_url` to the Token Factory endpoint, `llm.model` to a model ID and `llm.key_env` to `FILM_LLM_KEY`, then add `--config <path>` to `app.py`.
- Start Feya with `python3 deployment/amd/radeon_setup.py run --api feya -- python app.py` (port 8765). It prints a URL ending in `#access=<token>`; append that `#access=<token>` to the tunnel URL.
- `--as-local` starts a background reverse proxy on `127.0.0.1` (default port: app port + 10000) that rewrites `Host` and `Origin` to `127.0.0.1:<port>` before forwarding, and exposes the proxy port through the tunnel. **Anyone with the tunnel URL can then use the app as if they were local** (Feya has an access token, Film Studio and Lantern Town do not), so do not share the URL and run `tunnel --stop` when you are done.
- Blocked by the cluster egress proxy (`403`): `api.tavily.com`, `restapi.amap.com`, `mcp.amap.com`, `image.kuaipao.pro`, `kuaipao.ai`, `queue.fal.run`, `zh.wikivoyage.org` (only `prepare.py --refresh` in Chapter 4), and `openaipublic.blob.core.windows.net` (tiktoken encodings). Chapter 1 exits without `TAVILY_API_KEY`: when neither the environment nor `code/chapter01/.env` provides it, `run ch01` fills in a placeholder, so searches fail and the answer can only draw on the local documents without reliable source links. Chapter 3's default task asks for search sources and stops on its context budget when every search fails; pass a `--task` that does not need web search. The Chapter 6 web workbench can use the Ark config (`config.ark.example.json`) instead of fal.
- `run` rebuilds tiktoken's `cl100k_base` from a ModelScope copy of the same vocabulary and checks it against tiktoken's SHA-256, so Chapters 3–4 and Labs 5-1/5-3/5-4 never download it from the blocked host; if ModelScope is unreachable, `run` only prints a warning and those chapters still fail. Connections to `raw.githubusercontent.com` break off from the container (the TLS handshake fails); the runtime patch fetches the same commit from `codeload.github.com` instead, and each chapter's SHA-256 checks still apply.
