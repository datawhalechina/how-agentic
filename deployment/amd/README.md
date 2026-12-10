# AMD Radeon Cloud 算力与模型使用指南

- **注册与登录入口**：<https://developer.amd.com.cn/login?source=91kadjjnI>
- **Radeon Cloud 控制台**：<https://developer.amd.com.cn/radeon/?source=91kadjjnI>
- **How-Agentic 官方模板直达**：[Radeon Cloud 模板 · How-Agentic × AMD Radeon Cloud 快速上手实验台](https://developer.amd.com.cn/radeon/templates/5843/preview?source=91kadjjnI)
- **English Guide**: [README_EN.md](README_EN.md)

没有本地 GPU 或不想配置 Linux 驱动时，可直接使用 **AMD Radeon Cloud（开发者云）** 运行本书实验。平台提供国内网络直连的 **AMD Radeon PRO W7900D（48 GB 显存，ROCm 10.1）** 容器实例，以及免开卡、每日自动刷新的 **Token Factory 免费大模型 API**。本目录下的 `radeon_setup.py` 与 `rocm_runtime_patch.py` 在不改动任何 `code/` 源码的前提下，完成了 ROCm 隔离环境配置、Token Factory 协议兼容、`/models` 挂载探测与第 9 章视频解码适配。

![How-Agentic × AMD Radeon Cloud 四步上手总览](../../docs/assets/amd/00-overall-workflow.svg)

<em>图 1 How-Agentic × AMD Radeon Cloud 四步闭环流程：注册领积分 → 两步兑换算力时长 → 按需选择在线 API 或公共模板容器 → 运行实验并销毁实例。</em>

---

## 一、注册登录与算力时长兑换

Radeon Cloud 中国区账号与 **AMD AI 开发者计划中文站** 绑定，但门户积分与云控制台积分不会自动划转。下图汇总了页面上三类额度的区别与完整流转路径：

![Radeon Cloud 三类额度关系与算力券两步兑换流转图](../../docs/assets/amd/01-credits-flow.svg)

<em>图 2 门户「开发者积分」、云控制台「算力积分（Credits）」与「Token Factory 每日配额（pts）」的对应关系及有效期边界。</em>

### 1. 注册账号（默认送 100 小时单卡算力）

扫描下方二维码或访问 <https://developer.amd.com.cn/login?source=91kadjjnI>，使用 **`+86` 手机号或邮箱验证码、账号密码，或微信、魔搭社区（ModelScope）、CSDN、GitHub 第三方账号** 注册登录（免费加入，无需本地拥有 AMD 硬件，限一人一号）。

![扫码登录 AMD Radeon Cloud](../../docs/assets/amd/screenshots/00-qr-login.png)

<em>图 3 微信或浏览器扫码直达 AMD AI 开发者计划登录页。</em>

![AMD AI 开发者计划登录页](../../docs/assets/amd/screenshots/01-login.png)

<em>图 4 登录页支持手机号/邮箱验证码与密码登录，以及微信、魔搭、CSDN、GitHub 第三方账号一键登录。</em>

登录成功后，中文站首页个人卡片默认发放 **100 开发者积分**（按 `1 积分 = 1 小时` 可兑换 100 小时单卡 GPU 时长）。后续若参加高校工作坊、AMD AI DevDay 或开源共创获得 `DP-XXXX-XXXX-XXXX` 补给码，可在 **[开发者积分补给站](https://developer.amd.com.cn/points/devpoints?source=91kadjjnI)** 追加积分：

![AMD AI 开发者计划中文站首页个人积分与兑取算力入口](../../docs/assets/amd/screenshots/02-portal-home.png)

<em>图 5 中文站首页右侧展示当前「开发者积分」，点击「兑取算力 →」进入算力券生成页。</em>

![开发者积分补给站页面](../../docs/assets/amd/screenshots/05-points-supply.png)

<em>图 6 开发者积分补给站：提交活动参与记录或填入 `DP-` 补给券码补充门户积分。</em>

### 2. 两步把积分充入 Radeon Cloud

1. **中文站换出卡券字符串**：打开 **[兑取算力页](https://developer.amd.com.cn/points/redeem?source=91kadjjnI)** → 点击 **立即兑换** 输入小时数（**单账号每日上限 20 分**）→ 页面会提示「算力券将于 5 分钟内到账」，实测约**半小时**后页面底部兑换历史那一条才变成「将于 30 天后过期」并出现 **查看云算力券** → 点开后**完整复制**整串长字符（**30 天内必须充值，否则过期作废**）。这一步只生成卡券，积分**不会自动**进入 Radeon Cloud（在这之前 Radeon Cloud 积分一直是 0），必须完成下面第 2 步。

![中文站开发者积分兑换云算力卡券页面](../../docs/assets/amd/screenshots/04-points-redeem.png)

<em>图 7 第 1 步：在中文站将开发者积分兑换为云算力券字符串，并在底部历史记录中复制全文。</em>

2. **云控制台粘贴入账**：进入 **[Radeon Cloud 积分与用量](https://developer.amd.com.cn/radeon/activity?source=91kadjjnI)**（右上角个人菜单 → `积分与用量`）→ 点击 **兑换积分** → 忽略输入框内 `RDN-` 浅色占位提示，直接粘贴刚才复制的整串长字符并点击 **兑换**（即时到账，**有效期 90 天**）。

![Radeon Cloud 积分与用量页面](../../docs/assets/amd/screenshots/06-credits-usage.png)

<em>图 8 第 2 步：在云控制台右上角进入「积分与用量」，点击「兑换积分」。</em>

![兑换积分弹窗](../../docs/assets/amd/screenshots/07-redeem-dialog.png)

<em>图 9 粘贴完整算力券长字符串提交即可到账。若提示无效，请前往「设置」确认底部 AMDAI 账号状态为「已绑定」。</em>

---

## 二、选择模板与启动环境

每个账号同一时间最多运行 **1 台** 实例。启动前请先按下方决策树选择最匹配的启动路径与存储模式：

![Radeon Cloud 启动方式决策树与容器四大存储目录生命周期](../../docs/assets/amd/02-launch-decision.svg)

<em>图 10 四种启动路径对比（免开卡 API / 公共模板一键启动 / 自定义持久化 + 挂载模型 / 独占模型 API）及容器内目录持久化边界。</em>

### 前置必做（仅本地终端 SSH 需要）：先配公钥再开机

> **顺序不可颠倒**：需要使用本地终端 `ssh` / `scp` 时，必须在**启动实例之前**打开右上角 **[设置](https://developer.amd.com.cn/radeon/settings?source=91kadjjnI) → SSH 密钥 → 新建 SSH 密钥**，粘贴本机 `~/.ssh/id_ed25519.pub`（或 `id_rsa.pub`）公钥内容。未配公钥启动的实例不会开启 SSH 服务，若仅用浏览器网页端 JupyterLab 则可跳过此步。

![在设置页面添加 SSH 公钥](../../docs/assets/amd/screenshots/11-settings-ssh.png)

<em>图 11 在「设置 → SSH 密钥」中预先保存 `.pub` 公钥，后续每次启动实例会自动注入。</em>

### 方式 A（推荐）：从「作品集（模板库）」一键启动 How-Agentic 公共模板

无需手动选镜像或克隆代码，打开顶部 **[作品集（模板库）](https://developer.amd.com.cn/radeon/gallery?source=91kadjjnI)**，搜索 **`How-Agentic`**（或 **`Datawhale`**）：

- **免开机预览**：点击模板卡片上的 **预览**，不消耗积分即可在线浏览引导讲义。
- **一键拉起**：确认当前无其他运行中实例后点击 **启动**。启动对话框里的「自动销毁」**默认选中 `2 天`**（提示最多消耗 49 积分），忘记关机会一次用掉近一半注册赠送的积分，短实验先改成 **`2 小时`**（最多 3 积分），需要继续时在实例卡片点击「延长」。平台自动使用经实测验证的 **`PyTorch · Latest`（ROCm 10.1 · Python 3.12 · PyTorch 2.14）** 镜像克隆本仓库，就绪后点击 **打开 JUPYTERLAB** 即可直达 [`deployment/amd/quickstart.ipynb`](quickstart.ipynb)。
- **临时盘注意事项**：从公共模板一键启动默认挂载**临时工作区**（销毁实例后数据清空）。完成微调后请右键 `Download` 或通过 `scp` 及时导出检查点。如需跨天保留 8 GB 底模与训练产物，请改用下方「方式 B」。

![Radeon Cloud 作品集（模板库）页面](../../docs/assets/amd/screenshots/12-gallery-overview.png)

<em>图 12 在顶部「作品集」搜索 How-Agentic / Datawhale 即可直接预览或一键启动配套环境。</em>

### 方式 B（跨天微调推荐）：首页勾选「自定义」开启持久化 `/workspace` 与模型挂载

运行实验 `5-5`（Qwen3-4B 微调）或实验 `9-2`（SmolVLA 机器人策略训练）且希望跨实例保留模型权重时，在 **[控制台首页](https://developer.amd.com.cn/radeon/?source=91kadjjnI)** 打开右上角 **自定义** 开关：

![勾选自定义后展开镜像、持久化存储与模型挂载配置](../../docs/assets/amd/screenshots/09-launch-customize.png)

<em>图 13 首页打开「自定义」后配置镜像、资源池、持久化 `/workspace`、只读挂载模型与自动销毁时长。</em>

| 配置项 | 本项目推荐选择 | 原因说明 |
| --- | --- | --- |
| **部署类型** | `Notebook` | 同时提供浏览器 JupyterLab、系统终端与 SSH 连接 |
| **镜像（必核对）** | **`PyTorch · Latest`** (`ROCm 10.1.0 · Python 3.12 · PyTorch 2.14.0`) | 系统级预装 ROCm `torch 2.14` 与 `amd-smi`，匹配第 3、4、5、9 章依赖锁文件并支持快速创建隔离虚拟环境 |
| **资源池** | 选「规格」右上角显示 **有空闲** 的资源池（如 `HF`） | 显示「已满」时启动容易失败，不同资源池可选的自动销毁时长也有差异 |
| **工作区存储** | **`持久化 /workspace`** | **开机后不可更改**。仅 `/workspace` 内文件跨实例保留，`radeon_setup.py` 会自动将权重与数据存至 `/workspace/how-agentic-data` |
| **挂载模型（可选）** | 按需挂载或选 `不挂载` | 平台公共模型以只读方式挂至 `/models`。`radeon_setup.py` 会自动扫描 `/models` 校验 SHA-256 并建立零拷贝软链，未命中时再走 ModelScope 国内源下载 |
| **自动销毁** | 短实验选最短档（如 `2 小时`） | 从 `Ready` 起按时限自动销毁实例，防止忘记关机耗尽积分。需要继续运行时可在实例卡片点击「延长」 |

实例走完 `已请求 → 调度中 → 准备中 → 启动中 → 就绪` 后，首页卡片即可一键打开 **JupyterLab** 或复制 `ssh root@<IP> -p <端口>` 登录：

![实例就绪控制卡片](../../docs/assets/amd/screenshots/20-instance-card.png)

<em>图 14 实例就绪卡片：点击「打开 JUPYTERLAB」进入网页工作台，或复制下方命令通过本地终端 SSH 登录。</em>

![JupyterLab 界面与顶部资源监控栏](../../docs/assets/amd/screenshots/21-jupyterlab-ui.png)

<em>图 15 JupyterLab 顶部内置实时状态栏，直接显示 `/workspace` 用量、GPU/显存占用、运行耗时及红色销毁按钮。</em>

> **通过自定义模式启动后拉取本仓库**（`PyTorch · Latest` 无需预装 `git`，在 JupyterLab 打开 **Terminal** 直接用 Python 拉取解压）：
> ```bash
> python3 -c "import io,shutil,urllib.request,zipfile; d=urllib.request.urlopen('https://github.com/datawhalechina/how-agentic/archive/refs/heads/main.zip').read(); zipfile.ZipFile(io.BytesIO(d)).extractall('/workspace'); shutil.move('/workspace/how-agentic-main','/workspace/how-agentic')"
> cd /workspace/how-agentic
> python3 deployment/amd/radeon_setup.py doctor
> ```

---

## 三、用 Token Factory 与「模型 API」支持全书实验

### 1. 免开卡免费调用：Token Factory（支持第 1–7 章、第 10 章及 AI 伴学）

点击控制台顶部 **[TOKEN FACTORY](https://developer.amd.com.cn/radeon/tokenfactory?source=91kadjjnI)**，无需启动任何 GPU 容器即可复制接口地址 `https://developer.amd.com.cn/radeon/api/v1` 与 API 密钥，按标准 OpenAI 或 Anthropic 协议调用 16 款在线模型。**每个 API 密钥每天都有免费基础额度**（北京时间 `00:00` 恢复，基础档额度与速率随用户量动态调整）。打开「积分兑换」后，每天首次调用消耗 1 积分，当天额度提升为基础档的 2 倍，每分钟最多 30 次请求。

![Token Factory 顶部配额档位开关与 API 密钥复制面板](../../docs/assets/amd/screenshots/17-token-factory-top.png)

<em>图 16 Token Factory 面板：「积分兑换」开关保持关闭即使用每日免费基础档，下方可直接复制接口地址与 API 密钥。</em>

![Token Factory 在线模型列表与实时负载状态](../../docs/assets/amd/screenshots/18-token-factory-models.png)

<em>图 17 模型卡片显示用途（LLM / VLM / Classifier）、实时状态（Idle / Busy / At capacity）与当前负载。</em>

本书各章节与 Token Factory 的推荐模型搭配（均已通过实机联调）：

| 适用章节 / 场景 | 推荐 `model` ID |
| --- | --- |
| **第 1–4 章** 旅行助手、Harness、MCP/Skills、RAG | `Qwen4-35B-A3B` 或 `DeepSeek-V4-Flash` |
| **实验 3-4** 前缀缓存（Prefix Cache）复用 | `Qwen4-35B-A3B` |
| **第 5 章** Feya 助手、`5-1~5-4`、`5-5` API 整理器对照 | `Qwen4-35B-A3B`（1M 上下文） |
| **第 6 章** 短片工作台编排与分镜看图审阅 | `Qwen4-35B-A3B` / `Gemma-4-31B-IT` / `MiniCPM-V-4.7-35B-A3B` |
| **第 7 章** 灯火小镇与技能/代码自进化 | `DeepSeek-V4-Flash` / `Qwen4-35B-A3B` |
| **第 10 章（本机 Docker）+ Claude Code 伴学** | OpenAI: `.../radeon/api/v1`<br>Anthropic: `.../radeon/api` |

在云容器内只需一行命令，即可将 Token Factory 写入统一凭据（`~/.config/how-agentic/api.json`，后续加 `--api` 自动注入各章程序）：

```bash
export RADEON_API_KEY="rc-你的密钥"
python3 deployment/amd/radeon_setup.py configure-token-factory --from-env --model Qwen4-35B-A3B
```

经 `radeon_setup.py run` 启动的程序会自动加载 `rocm_runtime_patch.py`。它只处理经 `urllib`（`urlopen`、`build_opener(...).open(...)`，即 `OpenerDirector.open`）和 `httpx` 的 `Client.request`（含 `.post()` 等）发往 Token Factory 的请求。第 5 章 5-1 和 5-4 的摘要生成（`summary.py`）走 OpenAI SDK（httpx 的 `Client.send`），第 6 章 6-1～6-4 的 `shared/transport.py` 用 `http.client` 直连，都不在补丁范围内；5-3 的实验、5-4 的问答（`qa.py`）经各自的 `transport.py` 调 `httpx.Client.post`，A-MEM、Feya、片场也用 `httpx.Client.post`，都在范围内。补丁做两处兼容：

- **去掉值为 `null` 的推理字段**：Token Factory 的回复带 `"reasoning_content": null`，智能体把回复原样放回对话再请求时会被拒收（HTTP 400 `ZodError`），补丁在发出前去掉 assistant 消息里值为 `null` 的 `reasoning_content`、`reasoning`。
- **默认关闭思考**：`Qwen4-35B-A3B` 默认开启思考，第 1 章写最终答案会超过程序 45 秒的读超时。没有显式设置思考开关的 chat 请求，补丁默认加上 `chat_template_kwargs: {"enable_thinking": false}`；代码里已经写了开关的请求照原样处理。想保留模型默认的思考，启动时加环境变量 `HOW_AGENTIC_TF_KEEP_THINKING=1`，例如 `HOW_AGENTIC_TF_KEEP_THINKING=1 python3 deployment/amd/radeon_setup.py run --api feya -- python app.py`（Feya 设置里取消「关闭深度思考」时不会发送开关，同样要加这个变量才会开启思考）。对比思考条件的实验也要加这个变量，例如第 5 章 A-MEM 扩展的 `json_output_adapter`（模型默认）和 `nonthinking_adapter`（显式关思考）两组：不加的话，在 Token Factory 上两组都会被关掉思考，对比就没有意义。

### 2. 高阶无速率限制推理：切换部署类型为「模型 API」

若需开展大规模并发评测而不受基础档速率限制，或想将自己微调导出的 **实验 5-5 模型 / 第 8 章已训练 RL 模型（`jjyaoao/how-agentic-calculator-grpo`、`jjyaoao/how-agentic-returns-gigpo`）** 部署为独立 OpenAI 接口，可在控制台首页将部署类型切换为 **模型 API**，点击「自定义模型」后填写模型来源与 `vllm serve` 启动命令（按 `1 积分 / 小时` 计费）：

![切换部署类型为独占模型 API](../../docs/assets/amd/screenshots/10-launch-model-api.png)

<em>图 18 部署类型切为「模型 API」：当前暂无公共模型模板，点击「自定义模型」填写模型来源（选 ModelScope 时会先安装客户端）与 vLLM 启动命令，即可拉起独占推理端点。</em>

---

## 四、容器内实验使用流程与章节支持全景

全书 `code/` 目录保持 **零修改**，统一通过 `python3 deployment/amd/radeon_setup.py` 管理隔离环境、补丁注入、材料校验与端口映射：

![How-Agentic 全书十章在 AMD Radeon Cloud 上的运行支持与零侵入适配架构图](../../docs/assets/amd/03-chapter-architecture.svg)

<em>图 19 全书章节在 Radeon Cloud 上的分级支持矩阵与 `deployment/amd/` 零侵入运行时补丁架构。</em>

### 1. 章节与实验覆盖

> ✅ 表示已在 Radeon Cloud（W7900D 48 GB · 55 GiB RAM · `PyTorch · Latest` ROCm 10.1）实机验证支持。◐ 表示局部环节支持或需与本地协同。⛔ 表示因超出单卡容器显存、内存或存储配额，或缺少桌面、Docker 权限及受集群出网代理限制而在容器内拦截（由 `radeon_setup.py check-gpu` 自动提示边界）。

| 篇 / 章 | 核心实验 / 主题 | Token Factory API | W7900D 容器 (CPU/应用) | W7900D 容器 (ROCm GPU) | 本地协同 | 状态 |
| ---- | ---- | :----: | :----: | :----: | :----: | :----: |
| **上篇：智能体基础** | | | | | | |
| [Ch 1 认识智能体](../../docs/zh/part01/chapter01.md) · [代码](../../code/chapter01/README.md) | 旅行助手 Agent Loop、请求执行与反馈控制 | ✅ | ◐ | | ✅ | ✅ |
| [Ch 2 工具与执行](../../docs/zh/part01/chapter02.md) · [代码](../../code/chapter02/README.md) | Harness、参数校验、本地 MCP、Skills、按需发现 | ✅ | ◐ | | ✅ | ✅ |
| [Ch 3 理解上下文](../../docs/zh/part01/chapter03.md) · [代码](../../code/chapter03/README.md) | 3-1 分词、3-2 压缩回读、3-3 本地 KV 缓存、3-4 前缀缓存 | ✅ | ✅ | ✅ | | ✅ |
| [Ch 4 知识与记忆](../../docs/zh/part01/chapter04.md) · [代码](../../code/chapter04/README.md) | 本地向量召回 + 重排（RAG）、跨会话偏好 Memory | ✅ | ✅ | ✅ | | ✅ |
| **下篇：专题设计与实践** | | | | | | |
| [Ch 5 智能体记忆](../../docs/zh/part02/chapter05.md) · [代码](../../code/chapter05/README.md) | Feya 个人助手、5-1~5-4 记忆实验、A-MEM 扩展（含 `rc-tunnel`） | ✅ | ✅ | ✅ | | ✅ |
| [Ch 5 实验 5-5](../../code/chapter05/5-5_memory_writer/README.md) | **Feya 小模型记忆整理微调（Qwen3-4B LoRA SFT）与本地推理评测** | ✅ | ✅ | ✅ | | ✅ |
| [Ch 6 多智能体协作](../../docs/zh/part02/chapter06.md) · [代码](../../code/chapter06/README.md) | 咕铛的厨房：多角色编排、VLM 审阅、内置静态 FFmpeg 合成 | ✅ | ✅ | | ◐ | ✅ |
| [Ch 7 自进化智能体](../../docs/zh/part02/chapter07.md) · [代码](../../code/chapter07/README.md) | 灯火小镇网页交互（`rc-tunnel`）、7-1~7-3 技能与代码演化 | ✅ | ✅ | | | ✅ |
| [Ch 8 实验 8-2 / 8-4 + 策略评测](../../code/chapter08/README.md) | 退货环境检查、客户改意扩展 + **基座 vs GRPO/GiGPO 策略 ROCm 推理对比** | | ✅ | ✅ | | ✅ |
| [Ch 8 实验 8-1 / 8-3 在线训练](../../code/chapter08/ENVIRONMENT.md) | **计算器 GRPO / 退货 GiGPO 全参在线训练**（需 52–84 GiB 显存、150 GiB 内存、100–250 GB 存储） | | ⛔ | ⛔ | | ⛔ |
| [Ch 9 实验 9-2](../../code/chapter09/autodl/README.md) | **机器人小食铺：SmolVLA 视觉-语言-动作策略训练、离线验证与导出** | | ✅ | ✅ | ✅ | ✅ |
| [Ch 9 实验 9-1 / 9-3 / 小食铺仿真](../../code/chapter09/ENVIRONMENT.md) | 双臂机器人 SAPIEN Vulkan 物理仿真渲染与闭环控制（云训地跑） | | ⛔ | ⛔ | ✅ | ◐ |
| [Ch 10 Agent Infra](../../docs/zh/part02/chapter10.md) · [代码](../../code/chapter10/README.md) | Agent 工作台 Docker 沙盒隔离、断点恢复与预算控制（本机跑 Docker + 调免费 Token Factory） | ✅ | ⛔ | | ✅ | ◐ |

> 注：第 1–4 章标 `◐` 仅指实时外网 `Tavily 搜索` / `高德地图` 接口被集群出网代理拦截（返回 `403`），本地资料、MCP、Skills、RAG 与记忆主链路均已在云容器内实测通过。

### 2. 首次进入容器三步初始化

在打开的 `deployment/amd/quickstart.ipynb` 中依次运行单元格，或在终端项目根目录执行：

```bash
# 1) 检查 W7900D (48GB) ROCm 状态、容器内存/磁盘余量与 /models 挂载
python3 deployment/amd/radeon_setup.py doctor

# 2) 下载并按 SHA-256 校验全书共用实验材料包 (resources/)
python3 deployment/amd/radeon_setup.py materials

# 3) 按实验核查容器显存/内存/存储准入条件（例如 writer、food；超限实验会自动拦截提示）
python3 deployment/amd/radeon_setup.py check-gpu writer
```

### 3. 分场景启动命令速查

| 实验场景 | 一键准备与启动命令（在仓库根目录执行） | 关键技术说明 |
| --- | --- | --- |
| **第 1–4 / 5 / 6 / 7 章常规实验**（以第 4 章检索记忆为例） | `python3 deployment/amd/radeon_setup.py install retrieval`<br>`python3 deployment/amd/radeon_setup.py run --api retrieval -- python experience.py --help` | 快速创建隔离环境并复用系统 ROCm `torch`，加 `--api` 自动注入 Token Factory 凭据 |
| **实验 5-5：Feya 记忆模型 GPU 微调与推理评测**（`Qwen3-4B` LoRA SFT） | `python3 deployment/amd/radeon_setup.py check-gpu writer`<br>`python3 deployment/amd/radeon_setup.py install writer && python3 deployment/amd/radeon_setup.py models writer`<br>`python3 deployment/amd/radeon_setup.py run writer -- python run.py prepare`<br>`python3 deployment/amd/radeon_setup.py run writer -- python train.py --model /workspace/how-agentic-data/models/qwen3-4b --output /workspace/how-agentic-data/runs/writer-01 --batch-size 2 --accumulation 8`<br>`python3 deployment/amd/radeon_setup.py run writer -- python evaluate.py --backend local --model /workspace/how-agentic-data/models/qwen3-4b --adapter /workspace/how-agentic-data/models/writer --output /workspace/how-agentic-data/runs/writer-eval` | 针对 W7900D 48 GB 显存采用 `--batch-size 2 --accumulation 8`（实测占用约 17.3 GiB），完整支持微调与本地推理评测 |
| **实验 9-2：SmolVLA 机器人策略 GPU 训练与导出** | `python3 deployment/amd/radeon_setup.py check-gpu food`<br>`python3 deployment/amd/radeon_setup.py install food && python3 deployment/amd/radeon_setup.py models food-training`<br>`python3 deployment/amd/radeon_setup.py run food -- python shared/audit_data.py --root /workspace/how-agentic-data/chapter09/data --output /workspace/how-agentic-data/chapter09/prepared`<br>`python3 deployment/amd/radeon_setup.py run food -- python ../../deployment/amd/rocm_ch09_run.py --resources /workspace/how-agentic-data/chapter09 --output /workspace/how-agentic-data/chapter09/results/rocm-01 --run` | `rocm_runtime_patch.py` 自动提供按帧寻址的 `PyAV` 解码垫片（避免大视频块超出 55 GiB 容器内存）。训练完成后执行 `export_policy.py` 打包回本机驱动仿真 |
| **第 8 章：退货环境验证 + 已训练 GRPO/GiGPO 策略 ROCm 推理对比** | `python3 deployment/amd/radeon_setup.py run returns-env -- python run.py --verify --output /workspace/how-agentic-data/ch08-verify.json`<br>`python3 deployment/amd/radeon_setup.py install ch08-eval && python3 deployment/amd/radeon_setup.py models returns`<br>`python3 deployment/amd/radeon_setup.py run ch08-eval -- python ../../deployment/amd/rocm_ch08_eval.py returns --model /workspace/how-agentic-data/models/qwen3-4b --compare-model /workspace/how-agentic-data/models/returns --limit 16 --output /workspace/how-agentic-data/ch08-returns-compare.json` | 在单卡 W7900D 上真实运行多步交互轨迹，对比基座与 RL 训练后策略表现。`8-1`/`8-3` 在线训练因显存、内存与存储超限由 `check-gpu` 自动拦截 |
| **打开网页项目界面**（第 5 章 Feya / 第 6 章短片工作台 / 第 7 章灯火小镇） | 第 7 章小镇（默认端口 18770），终端 1：`python3 deployment/amd/radeon_setup.py run --api town -- python app.py --port 18770 --data /workspace/how-agentic-data/town`<br>终端 2：`python3 deployment/amd/radeon_setup.py tunnel 18770 --as-local`<br>第 6 章片场（默认端口 18766），终端 1：`python3 deployment/amd/radeon_setup.py run --api film -- python app.py`<br>终端 2：`python3 deployment/amd/radeon_setup.py tunnel 18766 --as-local`<br>第 5 章 Feya（默认端口 8765），终端 1：`python3 deployment/amd/radeon_setup.py run --api feya -- python app.py`<br>终端 2：`python3 deployment/amd/radeon_setup.py tunnel 8765`<br>小镇和片场之间切换：直接执行另一个的 `tunnel <端口> --as-local`<br>用完，或在 Feya 与片场、小镇之间切换前执行：`python3 deployment/amd/radeon_setup.py tunnel --stop` | 平台禁用 `ssh -L` 转发，`tunnel` 子命令调用容器内置 `rc-tunnel expose --port` 生成公网访问地址。片场、小镇只接受本机来源的请求，经隧道访问会 `403`；`--as-local` 先在后台起一个本机反向代理，把请求的 `Host`、`Origin` 改成 `127.0.0.1:<端口>` 再转给应用，隧道暴露的是代理端口（默认为应用端口 + 10000）。**同一时间只能开一个隧道**：已用 `--as-local` 开着隧道时，再执行 `tunnel <新端口> --as-local` 只把代理换到新应用，公网地址不变；从 Feya 切到片场、小镇（或反过来）要先 `tunnel --stop`，它会同时停掉隧道和本机代理。`tunnel --stop` 之后重开，公网地址会变（停掉的域名前缀进入隔离期），要重新复制地址。Feya 启动时终端会打印带 `#access=口令` 的地址，打开隧道地址时把 `#access=口令` 接在后面。片场不配模型也能打开 `/showcase` 看示例成片；要让它调用 Token Factory，按 `code/chapter06/film_studio/API_SETUP.md` 复制一份配置，`llm.base_url` 填 Token Factory 地址、`llm.model` 填模型 ID、`llm.key_env` 填 `FILM_LLM_KEY`，再给 `app.py` 加 `--config 配置路径` |

---

## 五、平台边界说明与防踩坑速查

| 事项 | 当前平台表现与边界 | 推荐处理方式 |
| --- | --- | --- |
| **第 8 章在线 RL 训练（`8-1` / `8-3`）** | 原实现峰值需 52.3–83.9 GiB 显存、150 GiB 内存及 100–250 GB 检查点存储（超出单卡容器 48 GB VRAM / 55 GiB RAM / 约 90 GiB 可用工作区），且绑定 CUDA `verl`/`flash-attn` | `check-gpu calculator/gigpo` 默认执行容器限制拦截。在 Radeon Cloud 运行 `8-2`/`8-4` 环境实验与 `rocm_ch08_eval.py` 已训练策略推理对比，并对照 `results/reference/` 学习曲线 |
| **出网代理拦截的域名（`403`）** | `api.tavily.com`（第 1 章必需，第 2、4 章可选）、`restapi.amap.com` 与 `mcp.amap.com`（第 2 章 2-3～2-5、第 3 章 3-2 与第 2～4 章地图插件）、`image.kuaipao.pro` / `kuaipao.ai` / `queue.fal.run`（第 6 章“咕铛”命令行案例的快跑线路和工作台的 fal 配置）、`zh.wikivoyage.org`（仅第 4 章 `prepare.py --refresh`）、`openaipublic.blob.core.windows.net`（tiktoken 编码文件）。ModelScope、Hugging Face、清华源、GitHub（`github.com`、`codeload.github.com`）、Token Factory、DeepSeek、通义、智谱、方舟均直通 | 实时搜索与高德路线在本机运行（本机仍可免费调 Token Factory）。第 1 章缺 `TAVILY_API_KEY` 会直接退出：环境变量和 `code/chapter01/.env` 里都没有 `TAVILY_API_KEY` 时，`run ch01` 自动填入占位值，搜索会失败，回答只能依据本地资料，不会附上可靠的来源链接；第 3 章默认任务要求附搜索来源，搜索全部失败时会触发上下文预算保护而停止，可用 `--task` 换成不联网的任务。第 6 章网页工作台改用 `config.ark.example.json`（方舟）。tiktoken 的 `cl100k_base` 由 `run` 自动从 ModelScope 词表重建并按 SHA-256 核对，第 3、4 章与 5-1、5-3、5-4 无需从被拦的地址下载；连不上 ModelScope 时 `run` 只打印提醒，这几章仍会失败 |
| **`raw.githubusercontent.com` 连不上** | 代理放行但连接中断（实测 TLS 握手失败）。第 5 章 5-1、5-3、5-4 的 LoCoMo 数据，A-MEM 扩展的上游文件从这里下载 | `rocm_runtime_patch.py` 在实验台里自动改从 `codeload.github.com` 下载同一提交的源码包并取出对应文件，各章原有的 SHA-256 校验照常生效 |
| **经隧道打开网页项目** | `rc-tunnel` 生成的是公网地址，同一时间只能开一个隧道（再开会提示 `a tunnel process is already running`）。片场、小镇自带的本机来源检查会挡住隧道请求（`仅供本机访问` / `请求来源不符`） | 片场、小镇用 `tunnel <端口> --as-local`，在两者之间切换时公网地址不变；在 Feya 与片场、小镇之间切换前先 `tunnel --stop`。`tunnel --stop` 之后重开，公网地址会变（停掉的域名前缀进入隔离期），要重新复制地址。经代理放行后，**拿到隧道地址的人都能像在本机一样操作应用**（Feya 有访问口令，片场、小镇没有），隧道地址不要外传，用完立即 `tunnel --stop` |
| **第 9 章物理仿真 & 第 10 章 Docker 沙盒** | 云容器无桌面 Vulkan 渲染与 Docker 守护进程（与 AutoDL 镜像边界一致） | 第 9 章采用「Radeon Cloud 云端训 9-2 + 本地电脑跑小食铺仿真」，第 10 章在本地开启 Docker 并连接 Token Factory 免费 API |
| **VS Code / Cursor Remote-SSH** | 平台禁止 SSH 端口转发（`ssh -L` / `-R` 均返回 `administratively prohibited`），远程 IDE 会卡在初始化 Server | 直接使用浏览器 **JupyterLab** 或本地终端纯命令行 `ssh` + `scp`，长时训练用 `nohup ... > /workspace/train.log 2>&1 &` 挂后台 |
| **切勿手动 `pip install torch`** | 默认源会下载 CUDA 版 PyTorch 覆盖系统 ROCm 环境，导致 `torch.cuda.is_available()` 变 `False` | 始终通过 `python3 deployment/amd/radeon_setup.py install <环境名>` 安装依赖（已内置 `rocm-pin.txt` 保护锁） |
| **随手销毁实例防扣积分** | 实例只要处于 `Ready` 状态即按整点扣 `1 积分 / 小时`，余额扣光会自动回收实例 | 实验结束后备份非 `/workspace` 产物，立即点击控制台首页或 JupyterLab 右上角的 **销毁实例 / Delete instance** |
