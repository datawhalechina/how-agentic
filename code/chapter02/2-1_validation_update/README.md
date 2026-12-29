# 实验 2-1：参数检查与版本冲突

本实验直接调用旅行助手的 `ToolRegistry` 与行程保存工具，对比两种截然不同的拒绝情形：请求参数格式不符合 Schema 约束，以及参数格式合法但携带的文件版本已经过期。

## 运行

在本实验目录执行（无需模型密钥）：

```bash
uv run --locked --project ../travel_assistant python run_experiment.py
```

程序会在临时目录中真实写入行程文件。运行结束后，打开 `experience.html` 对照每一步的工具名与反馈，并在 `itinerary.md` 中查看最终保存的内容。

实验依次执行三步验证：

1. 将行程正文故意传入数值，观察参数格式校验直接拒绝请求且原文件未受影响。
2. 先读取文件获得旧版本，再模拟另一项操作提前写入返程要求，随后携带旧版本提交修改，观察参数虽合法但版本校验仍拒绝覆盖。
3. 重新读取最新内容，将自己的修改与既有返程要求合并后再提交保存。

## 改变一个条件

保留最新版本号，只把最后一步提交的正文改成“下午改为室内活动。”，在本目录运行下面的对照实验。

```bash
uv run --locked --project ../travel_assistant python run_experiment.py --scenario omit-return
```

打开 `runs/omit-return/experience.html`，对比重新读取时的要求和保存后的正文。两组使用的版本号都有效，保存也都成功了，但对照组丢失了 16:00 前返程的要求。版本校验只能确认修改依据未过期，不能保证新正文保留了全部要求。默认实验的结果仍在原目录。

自定义 `--output` 时，请为 JSON 指定独立的文件。它不能与行程或结果页指向同一文件，即使文件名不同。

可运行 `uv run --locked --project ../travel_assistant python -m unittest -v test_validation_update` 离线核对两组结果。

## 接回助手

本实验直接复用 `travel_assistant/registry.py` 与 `plan_tools.py`，没有另写一套执行逻辑。完整旅行助手在模型发起保存请求时走的也是同一条校验链路，可在连续修改行程后翻看 `messages.json`，对照观察版本冲突、重新读取与合并写入的过程。

需要说明的是，当前文件工具通过进程内锁保护同一宿主进程里的版本核对与文件替换，不保证多个独立进程并发写入时的事务安全（跨进程场景需引入文件锁或数据库条件更新）。
