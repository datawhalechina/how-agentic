# 实验 2-2：未知结果与回读恢复

保存请求没有收到成功响应，并不代表文件没有写入。本实验继续使用旅行助手的行程工具，在真实写入完成后人为丢弃一次返回结果，演示如何通过回读确认状态。

## 运行

在本实验目录执行（无需模型密钥）：

```bash
uv run --locked --project ../travel_assistant python run_experiment.py
```

程序会实际写入文件，注入的异常仅用于模拟响应丢失，并不构建远程网络服务。运行后打开 `experience.html`，对照失败反馈与 `itinerary.md` 中实际保存的正文。

观察重点按顺序分为三步：先看首次调用返回的失败提示，再看按原参数直接重试触发的版本冲突，最后查看调用 `read_plan` 读回的真实文件正文。只有完成回读，调用方才能确认预期内容已经落盘。

## 改变一个条件

保持原请求“第二天 16:00 前返程。”不变，分别运行下面两条命令。每次实验都从新的临时目录开始。

```bash
uv run --locked --project ../travel_assistant python run_experiment.py --scenario before-write
uv run --locked --project ../travel_assistant python run_experiment.py --scenario manual-edit
```

- **写入前失败**。打开 `runs/before-write/experience.html`。如果按原参数重试，就会创建文件，掩盖第一次请求的结果。因此这组跳过重试，直接回读。`result.json` 中的 `blind_retry` 为 `null`，`readback.exists` 为 `false`，本次不导出 `itinerary.md`。
- **回读前手动修改**。打开 `runs/manual-edit/experience.html`。这组保留默认实验的版本冲突，随后模拟用户将返程时间改为 15:00。回读和导出的行程都保留 15:00，`desired_state_reached` 为 `false`。文件存在仍需核对正文，再按最新版本决定是否修改。

使用 `--output` 自定义 JSON 路径时，建议为各组指定不同的目录。JSON、行程和结果页须指向三个独立文件。写入前失败的实验不会改动输出目录中已有的 `itinerary.md`，结果页会标明该文件不属于本次结果。

可在本目录运行 `uv run --locked --project ../travel_assistant python -m unittest -v test_result_recovery`，离线检查三个场景的报告与文件。

## 用到完整助手

恢复流程完全复用既有的 `read_plan` 与 `save_plan`，行动循环无需增加特殊分支。工具把不确定的执行状态如实返回给模型，由模型先发起回读再决定后续动作，避免盲目覆盖。

需要注意的是，本地文件回读可以确认当前文件内容，但不能证明所有外部操作都恰好执行了一次。支付、发货等不可逆的远程业务操作，仍须依赖服务端对操作身份、幂等键或状态查询的原生支持，不能直接将本文件实验等同于分布式幂等实现。

## 读代码

打开 [run_experiment.py](run_experiment.py)，先找到 `main` 调用 `save_plan` 的位置，再定位人为丢弃返回值的地方，最后对照 `read_plan` 读回的结果，区分接口返回状态与实际落盘状态。
