# 旅行助手：组织下一轮输入

本章沿用第 2 章的行动循环、工具登记与行程保存能力，并在每次模型调用前引入上下文组装器：完整对话继续留在历史记录中，已确认约束与当前轮次优先进入本轮输入，较早轮次的长工具正文则归档保存，需要细节时再按标识回读。

## 准备环境

在 `code/chapter03/travel_assistant` 目录打开终端，使用 `.python-version` 指定的 Python 版本与 `uv` 安装锁定依赖。

如果尚未安装 `uv`，先执行 `python -m pip install uv==0.12.23`，再在本目录同步环境：

```bash
uv sync --locked
```

> **使用 pip 的替代方式**：在独立虚拟环境中安装 `requirements-lock.txt`，启用 MCP 组合时安装 `requirements-mcp-lock.txt`（两者均由同一 `uv.lock` 导出）。

将 `.env.example` 复制为 `.env`，按第 2 章相同方式填写模型服务地址、模型 ID、API 密钥与 Tavily 搜索密钥。本章主体程序可独立运行；地图连通性自检复用第 2 章脚本。以下命令适用于 Windows、macOS 与 Linux。

## 先查看输入

在连接模型前，可以先运行四项本地练习，直观观察输入组装的内部行为（均不调用远端模型）：

```bash
uv run --locked python practice.py input
uv run --locked python practice.py state
uv run --locked python practice.py budget
uv run --locked python practice.py recover
```

这四个子命令分别演示四个环节。

- `input`：查看一次最小规模的组装输入。
- `state`：观察用户确认如何更新当前约束而不改写旧历史。
- `budget`：观察预算收紧后，长工具正文如何转为预览并退出输入。
- `recover`：通过工具登记表调用 `read_archive` 取回归档原文（该练习放宽了预算以容纳完整原文，不代表原文总能放回原本的小预算）。

上述练习中的长历史由程序构造，归档回读则真实读写本地归档文件。每次运行均会创建独立输出目录，建议对照 `history.json` 与 `request.json`，再查看 `state.json` 与 `diagnostics.json`。本地预算估算默认使用 `cl100k_base` 参考分词器（首次运行可能下载分词表），该计数仅用于内部控制，不等同于远端模型服务的精确计费。

## 连续修改行程

```bash
uv run --locked python run.py
```

首轮运行时，助手读取 `A.md` 与 `B.md`，搜索资料并保存 `itinerary.md`。之后可以继续通过对话提问，也可以使用以下命令明确更新已确认的约束：

```text
/walk 5
/budget 1200
/return 16:00
/quit
```

这些更新命令会把新值写入 `TaskState`，并提示模型读取、修改、保存和回读现有行程。普通自然语言消息同样会进入对话历史，但程序不会自动从中提取状态字段。这种设计便于先观察确定性的状态更新，如果后续扩展自然语言提取，也应先经用户确认再写入。

初始约束值来自 `config.toml` 的 `constraints` 段，与默认资料中的预算、步行和返程要求一致。更换资料文件时请同步更新该配置。使用 `--task` 指定其他任务时，程序不会自动加载默认约束。运行 `practice.py` 时，可通过 `--budget` 与 `--reserve` 参数调节预算与预留空间。

运行目录中保留了五类输出文件（可能包含个人旅行信息，请勿直接公开）。

- `itinerary.md`：实际保存的行程方案。
- `messages.json`：完整会话历史。
- `requests.jsonl`：每次实际发往模型的输入视图与预算诊断。
- `usage.jsonl`：模型服务返回的真实用量统计。
- `archive/`：归档保存的长工具原文。

如需同时启用 MCP 与 Skill，使用独立开关：

```bash
uv sync --locked --extra mcp
uv run --locked --extra mcp python run.py --mcp --skill
```

仅运行首轮后自动退出可加上 `--once`。本程序不提供跨进程会话恢复，也不执行真实订票或预约。

## 阅读与修改

建议按以下顺序阅读源码：先看 `context.py` 中的 `TaskState`，再看 `split_turns` 如何维持工具请求与结果的成对完整，最后看 `ContextBuilder.build` 如何筛选旧轮次与核验预算。`harness.py` 在调用模型前接入了组装步骤，`loop.py` 与第 2 章保持一致。

你可以尝试修改 `config.toml` 中的输入预算与预留空间，观察哪些旧轮次被移出输入。当前轮次与已确认状态受到保护，不会在超限时被静默丢弃，必选内容超限时程序会直接停止并提示。由于旧轮次按从近到远选取、长工具正文以预览与归档标识替代，这种策略不保证保留所有早期细节，原文回读也可能受限于当前预算。作为扩展练习，你可以尝试支持由用户显式标记必须保留的轮次，对照输入规模与最终产物的变化。

## 按需发现工具

传入 `--discovery` 后，模型先查看名称与用途目录，再按需加载完整工具定义，可与 `--mcp`、`--skill` 组合使用：

```bash
uv run --locked --extra mcp python run.py --mcp --skill --discovery
```

目录来自同一份登记表，未加载的工具无法执行，已加载工具的调用仍须经过原有参数与执行条件检查。该开关仅控制上下文中的工具定义可见性，不替代业务权限控制。

## 查询真实地图路线

按[地图服务配置](地图服务配置.md)填写高德 Web 服务 Key 后，可执行：

```bash
uv run --locked --extra mcp python run.py --maps --skill --task "从杭州龙翔桥去断桥，查询步行距离，保存行程并回读"
```

`--maps` 用于接入高德地图工具，`--mcp` 保留用于演示本地资料 MCP 服务，两者均不替代原有的文件工具。
