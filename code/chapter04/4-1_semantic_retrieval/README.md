# 实验 4-1：不同说法能否找到同一份资料

本实验用两种方式查找同一类信息：先直接输入资料中的规范名称，再换成更自然的日常表述，对比词项检索与向量检索分别召回了哪些原文片段。

如果想先浏览已有结果，按[本章材料准备](../MATERIALS.md)解压资源包后，在本地打开 `resources/chapter04/4-1_semantic_retrieval/recorded_cases/experience.html`，再自行更换问题或检索方式重新运行。

## 运行

在本实验目录执行：

```bash
uv run --locked --project ../travel_assistant --extra retrieval python run_experiment.py
```

首次运行会下载固定版本的 BGE 中文嵌入模型，全程在本地 CPU 上计算，不需要生成模型 API。运行结束后，用浏览器打开终端提示的 `experience.html`。页面按问题并排展示两种方法排名前三的片段，展开“完整片段与附近原文”可对照查看周边语境（黄色高亮部分为命中片段）。

默认先对照“茶文化”问题的两种问法，传入 `--case history` 或 `--case station` 可切换为历史建筑或车站问题。观察时先对照同一问题的两种问法：关键片段的名次变了吗？所需依据是否仍在前列？随后再比较不同方法。向量检索有助于找回措辞不同但语义相近的段落，但有时也会把话题相近却不属于目标城市的段落排到前面。对比时请重点看原文内容而非直接比较打分，BM25 得分与向量余弦相似度处于不同数值尺度。

示例资料为杭州、苏州维基导游条目的固定快照（共约 1.75 万字符），来源与许可协议随结果一并保存，其中的年份、交通与开放信息不代表当前实时状态。

## 改变一个条件

替换为自己的提问：

```bash
uv run --locked --project ../travel_assistant --extra retrieval python run_experiment.py --query "我想在杭州找一个能了解运河生活的地方"
```

保持问题与资料不变，同时对比词项、向量、RRF 融合与重排四种模式：

```bash
uv run --locked --project ../travel_assistant --extra retrieval python run_experiment.py --modes lexical dense hybrid rerank
```

启用重排会下载固定版本的多语言 MiniLM 模型。检查结果时先确认关键原文是否已进入前序候选，再看重排是否将其提前（重排无法补回原本不在候选集中的内容）。

常用进阶参数说明如下。

- 用 `--size 280 --overlap 80` 调整片段长度和重叠字符数。展开结果时，页面会高亮整个命中片段，并在前后各显示最多 250 个字符。超出 `read_source` 单次 2000 字符的上限时，实验会分次回读并拼接原文。
- `--modes lexical`：仅运行无需下载权重的词项检索基线。
- `--embedding-path` / `--reranker-path`：指定本地已下载的完整模型目录（嵌入模型目录须保留原模型的池化与配置文件）。
- `--knowledge`：切换为自定义的 Markdown 资料目录。

## 读代码

`run_experiment.py` 负责组织测试问题与渲染对比页面，底层检索完全复用主项目代码。建议先沿 [knowledge.py](../travel_assistant/knowledge.py) 的 `documents`、`chunks` 与 `rank_lexical` 理清词项检索，再打开 [retrieval.py](../travel_assistant/retrieval.py) 查看 `make_ranker` 如何切换向量、融合与重排。`search` 负责召回候选，`read_source` 负责按出处区间回读原文，下一实验将把这两个工具正式接入完整问答循环。
