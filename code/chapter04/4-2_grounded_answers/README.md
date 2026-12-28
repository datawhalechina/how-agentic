# 实验 4-2：让回答有据可查

如果想先查阅已有结果，按[本章材料准备](../MATERIALS.md)解压资源包后，在本地打开 `resources/chapter04/4-2_grounded_answers/recorded_cases/experience.html`，再通过下方命令运行自己的版本。

本实验让旅行助手从杭州、苏州长篇指南中查找杭州东站的出口与地铁线路信息，运行后将回答中的每一条结论与实际读取到的原文逐一核对。

## 运行

先按[助手运行说明](../travel_assistant/README.md)配置模型服务，再在本实验目录执行：

```bash
uv run --locked --project ../travel_assistant python run_experiment.py
```

打开终端提示的 `experience.html`，页面并排呈现最终回答、检索命中的片段与回读范围。核查时先确认回答是否准确区分了两个地铁站名及其对应线路，再检验引用的原文是否真正支撑该结论（引用了正确文件名，并不等于该段落包含全部细节）。

运行期间，模型沿既有行动循环自主调用 `search_knowledge` 与 `read_source`，程序既不预设查询顺序，也不提供参考答案。用于人工核对的检查要点存放在 `cases/long_guide/questions.json`，不会送入模型。

对照 `messages.json` 时，在每条助手回复中按调用标识匹配紧随其后的工具结果。不同回复可能复用同一标识。证据页只统计当前问题的检索命中和成功回读，回读字数不含检索片段。可在本实验目录运行 `uv run --locked --project ../travel_assistant python -m unittest test_evidence` 离线验证。

## 继续追问资料的边界

```bash
uv run --locked --project ../travel_assistant python run_experiment.py --question missing_live_status
```

该测试专门询问“明天开放的安检口与准确排队时长”这类静态指南无法提供的实时信息，用于检验助手能否如实说明未知，而不是把“建议提前预留时间”改写成确定的排队分钟数。

此外，`--question canal_history` 考查对大运河多处段落的综合整理，`--task "你的问题"` 则允许直接输入自定义问题。分析时先核对最终回答，再展开工具出处定位信息是在检索、回读还是生成环节遗漏的。

## 使用上一实验的检索方法

```bash
uv run --locked --project ../travel_assistant --extra retrieval python run_experiment.py --retrieval rerank
```

该命令仍运行同一个旅行助手，仅将底层排序器切换为融合加重排。横向对比两次运行时，需同步核对模型发出的查询词与实际读到的原文。由于模型可能自主构造不同的查询词，不能把全部回答差异简单归因于排序算法。实验 4-1 固定了查询词，适合单独评估检索本身，本实验则用于检验端到端的问答表现。

示例指南由维基导游贡献者编写，固定版本、贡献历史与 CC BY-SA 4.0 许可信息见[来源清单](../travel_assistant/cases/long_guide/sources.json)。本地快照仅用于学习核对，不代表最新运营状态。

## 读代码

打开 [knowledge.py](../travel_assistant/knowledge.py)，先看 `register_knowledge` 如何登记检索与回读工具，再顺着 `search` 与 `read_source` 追踪候选返回和原文回读逻辑。是否继续补查由既有行动循环与模型自主决定，实验配置仅定义问题而不预设答案。
