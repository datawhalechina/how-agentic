# 第 1.3 节：旅行助手的 Agent Loop

本程序通过支持原生 Function Calling 的 OpenAI 兼容 Chat Completions 接口，读取本地旅行偏好与行程约束，再调用 Tavily 搜索网页资料，最终生成杭州两日游建议。模型服务的接口地址、密钥与模型 ID 均可按需配置，不依赖任何智能体框架或厂商专用 SDK。

## 准备模型与搜索服务

### 模型服务

所选模型服务需要支持 `POST /chat/completions`、`tools`、`tool_calls` 以及按调用编号关联的 `tool` 消息。普通对话接口可用，并不意味着该模型支持工具调用，选型前请先核对服务商的官方文档。若改用其他接口协议，只需调整 `call_model`，文件读取、网页搜索与核心循环均可保持不变。

请先在模型服务平台获取 API 密钥、接口根地址（Base URL）以及支持工具调用的模型 ID。

- **DeepSeek**：登录 [DeepSeek 开放平台](https://platform.deepseek.com/)创建 API 密钥，对照[接口文档](https://api-docs.deepseek.com/)确认模型 ID，接口根地址为 `https://api.deepseek.com`。
- **阿里云百炼**：可参考[兼容接口说明](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope)填写对应地域的根地址、密钥与模型 ID。
- **其他兼容服务**：按各自官方文档填写，注意保持密钥、地域与接口地址一致。

### 网页搜索服务

程序使用 Tavily 为 `search_web` 提供网页检索能力。请登录 [Tavily 官方平台](https://app.tavily.com/)在 API 密钥入口获取密钥，具体位置可参考[官方入门文档](https://docs.tavily.com/)。该密钥通过环境变量 `TAVILY_API_KEY` 传入，与模型服务密钥各自独立，不要混用。

## 安装与运行

### 1. 准备 Python 3.13 虚拟环境

本章使用 64 位 Python 3.13。若本机尚未安装，请先前往 [Python 官方下载页](https://www.python.org/downloads/)安装对应系统版本，完成后重新打开终端。

在 `code/chapter01` 目录打开终端，按操作系统创建并激活独立的虚拟环境：

**Windows（PowerShell）**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

若系统未安装 `py` 启动器，确认 `python --version` 显示为 3.13 后，可将第一条命令改为 `python -m venv .venv`。若 PowerShell 因执行策略阻止激活脚本，可在同一目录打开命令提示符（cmd），改用 `.venv\Scripts\activate.bat` 激活，并在该窗口继续后续命令。

**macOS / Linux（bash 或 zsh）**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

若系统只有 `python3` 命令，确认 `python3 --version` 为 3.13 后使用 `python3 -m venv .venv`。Linux 下若提示缺少 `venv` 模块，请先通过系统包管理器安装与 Python 3.13 对应的 `venv` 支持包。

### 2. 安装依赖

激活虚拟环境后，三个系统执行相同的安装与检查命令：

```bash
python --version
python -m pip install -r requirements.txt
python -m pip check
```

确认版本号为 3.13 且依赖检查无报错。后续命令请保持在 `code/chapter01` 目录中执行，不要切换进 `travel_assistant` 子目录。如果重新打开终端，需要再次激活该虚拟环境。

若习惯使用 `uv`，可在 `code/chapter01` 目录直接执行：

```bash
uv sync --locked
uv run --locked python travel_assistant/main.py
```

`uv` 方式同样自动读取本章目录下的 `.env` 配置。

> **依赖版本说明**：本章根目录的 `pyproject.toml` 声明依赖范围，`uv.lock` 锁定完整依赖树，`requirements.txt` 与 `requirements-lock.txt` 均由同一锁文件导出。建议按锁定文件安装，不要无约束升级依赖。固定版本可以减少本地环境差异，但无法避免远端接口调整或模型下线。

### 3. 配置 `.env` 并启动

将 `code/chapter01/.env.example` 复制一份并命名为 `.env`（若本地已有 `.env`，保留原有配置即可）。使用文本编辑器打开 `.env`，按表填写四项配置，保存时确保文件名不是 `.env.txt`：

| 配置项 | 填写说明 |
| --- | --- |
| `BOOK_BASE_URL` | 模型接口根地址。保留服务商要求的 `/v1` 等前缀，不要包含 `/chat/completions`，也不要填写网页控制台网址 |
| `BOOK_API_KEY` | 模型服务的 API 密钥 |
| `BOOK_MODEL` | 服务商提供的、支持工具调用的模型 ID |
| `TAVILY_API_KEY` | Tavily 网页搜索密钥 |

配置完成后运行程序：

```bash
python -X utf8 travel_assistant/main.py
```

程序严格使用所填模型 ID 发起请求，不会自动切换模型。模型调用与网页搜索各自消耗对应平台的额度。程序固定读取 `code/chapter01/.env`，若系统已设置同名环境变量则以环境变量优先。请勿将真实密钥写入源码、偏好文件或运行记录。

运行正常结束后，终端会输出最终旅行方案与本次结果目录（默认位于 `travel_assistant/runs/` 下的时间戳子目录）。建议先查看 `answer.md`，再打开 `messages.json` 核实是否包含真实的文件读取与网页搜索结果。

### 常见问题排查

| 遇到的情况 | 优先排查项 |
| --- | --- |
| 提示缺少服务地址或模型名 | 核对 `.env` 是否保存在 `code/chapter01` 目录，对应字段是否已填写 |
| 提示找不到 Python 包 | 核对当前是否运行在 `.venv` 虚拟环境中，而非系统其他 Python 解释器 |
| 返回 HTTP 401 | 核对模型密钥是否有效，以及是否与所填接口地址匹配 |
| 返回 HTTP 404 或非 JSON 内容 | 核对是否误填了网页控制台地址，或重复拼接了 `/chat/completions` |
| 搜索请求失败 | 核对 Tavily 密钥、账户额度与网络连通性，确认未与模型密钥填反 |
| 达到调用上限 | 打开本次 `messages.json`，排查模型是否反复发起相同请求，不要将提前停止误当成任务完成 |

## 偏好与约束

随附的两份示例材料位于 `travel_assistant/documents/`，对应正文中的杭州两日游任务（总预算约 1500 元、不含往返大交通、以公共交通为主、每日步行不超过 8 公里），首次运行直接使用即可。

- `documents/A.md`：记录兴趣倾向、出行方式、步行上限与用餐偏好。
- `documents/B.md`：记录目的地、天数、预算范围、住宿位置、返程时间与日期状态。

在接口设计上，`read_document(name)` 接受资料目录内任意 UTF-8 文本文件的相对路径（支持子目录），不会把 `A.md`、`B.md` 固定写进工具定义或 Schema。程序会拒绝绝对路径、越界路径与不存在的文件。两份文件的用途与读取要求放在用户提示词 `TASK` 中，通用旅行规划原则放在系统提示词中。文件正文经工具返回进入上下文后，模型再针对缺失信息构造 `search_web` 查询关键词，而不会把完整偏好文件直接拼进搜索词。注意偏好内容会发往模型服务，搜索词会发往搜索服务。

## 原生函数调用

- **调用链路**：`TOOLS` 使用 JSON Schema 声明两个工具，`call_model` 将消息列表、工具定义与 `tool_choice="auto"` 一并发送至 Chat Completions 接口。收到 `tool_calls` 后，`run_tool` 解析参数并调用对应函数。循环先追加模型回复消息，再以 `role="tool"` 及匹配的 `tool_call_id` 写回工具结果。
- **协议边界**：程序仅依赖上述标准兼容字段，未启用 `strict` 模式，也未在公共请求中夹带厂商专属的思考开关或长度参数。工具名、路径与查询长度均由本地代码校验。若接入的服务需要专属参数或特殊推理字段，只需在客户端适配，无需修改核心循环。
- **运行限额**：网页搜索采用 `basic` 模式，单次最多返回 3 条结果、不请求 Tavily 代写综合回答，每条摘要截断至 1500 字符。单次运行上限为 6 次模型调用、8 次工具执行，其中网页搜索最多 4 次。搜索次数用尽会作为工具反馈告知模型，模型或工具总额度耗尽则立即停止。模型请求超时 45 秒，搜索超时 30 秒。这些属于次数与超时限制，不等同于 token 总预算。

## 查看运行结果

`travel_assistant/main.py` 与第 1 章正文中的代码段逐一对应，按正文顺序组装即可得到完全一致的程序。每次运行都会在 `travel_assistant/runs/` 下创建独立子目录，终端会打印具体路径，目录内包含两份核心文件。

- `messages.json`：记录本次运行全部模型消息、工具请求与工具结果，可对照第 1.3.4 节逐轮查看新增上下文。
- `answer.md`：正常结束时生成的旅行建议。若回复声明调用工具却没有给出请求、同一批请求的编号无效或重复，或最终回答为空，程序会报错并保留此前的消息。工具编号会在整批执行前检查，编号齐全但参数有误的请求仍会收到对应的错误反馈。

由于模型生成的随机性与网页内容的实时变化，你的搜索词、调用轮数与最终回复可能与正文示例不完全相同。核查时先确认偏好与约束确实进入了输入，再核对回答中的推荐是否基于实际查到的资料。消息衔接无误不能代替事实核验，本程序既不计算实际步行距离，也不会执行预约或订票。

在本章已安装依赖的环境中，从 `code/chapter01` 运行 `python -m unittest discover -s travel_assistant -p test_agent_loop.py -v` 可离线核对以上行为，无需配置密钥。

接口参考：[DeepSeek Tool Calls](https://api-docs.deepseek.com/guides/tool_calls/)、[Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search)、[tavily-python](https://pypi.org/project/tavily-python/0.8.4/)。
