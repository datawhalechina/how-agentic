# Companion Code

The text explains concepts and design rationale, while the companion code provides complete runnable implementations. Start by cloning the full repository and opening the `code/` directory: `chapter01` corresponds to Chapter 1, `chapter02` to Chapter 2, and so on. Each chapter's root `README.md` serves as its practical entry point, consolidating environment requirements, experiment materials, and launch commands.

## From Reading to Practice

Chapter 1 writes an agent loop directly in Python so you can observe every model call and tool execution clearly. Chapters 2 through 4 build upon the same loop, gradually introducing tool governance, context assembly, knowledge retrieval, and memory mechanisms. Every chapter preserves a self-contained implementation and independent dependency setup, so you can install and run any chapter without having run the previous one first.

When practicing, start by running the chapter's main case and compare the model's inputs, issued tool calls, and returned results against the text. Once you move into the chapter's focused experiments, change one condition at a time and observe how system behavior shifts.

## Before You Run

Standard Python examples target Python 3.13, with each chapter maintaining its own isolated virtual environment. Specialized experiments such as model fine-tuning or robot simulation follow the exact versions and dependencies specified in their chapter guides, where OS differences across Windows, macOS, and Linux are also documented.

After choosing a chapter, prepare it in the following order — there is no need to install dependencies for the entire book up front.

1. **Set up the environment.** Follow the environment guide linked from the chapter's `README.md` to create a virtual environment and install dependencies. Configure local credentials for model API experiments, or download specified weights and verify hardware requirements for local-model experiments.
2. **Prepare shared materials.** If the chapter requires external assets, follow [Download and Placement](../../../resources/下载与放置.md) to fetch the unified resource bundle and unpack its `resources` folder at the repository root alongside `code`. Both ModelScope and Hugging Face mirrors are provided; downloading once covers multiple chapters. Each chapter's `MATERIALS.md` explains how the assets are used.
3. **Launch the experiment.** Once material verification passes, return to the chapter's `README.md` and run the specified project or experiment directory. Entry points vary across experiments; follow each directory's own guide.

After unpacking the resource bundle, the repository layout should look like this:

```text
how-agentic/
├── code/                   # Programs and per-chapter run guides
└── resources/              # Unpacked shared materials
    ├── 下载与放置.md
    └── MANIFEST.json
```

Run `python code/materials.py` from the repository root. When the terminal reports that materials are ready, the bundle is complete and version-matched, and all scripts will automatically resolve assets from their expected paths without editing source code. Note that this check does not replace dependency installation, model downloads, or API configuration.

The unified resource bundle contains recorded experiment runs, selected media assets, and fixed training datasets; model weights are downloaded separately. Pretrained/fine-tuned checkpoints for Chapters 5, 8, and 9 are hosted on both ModelScope and Hugging Face and can be fetched on demand per chapter guide. Figures and sample videos used in the manuscript are already included in the GitHub repository, so reading the text alone requires no extra downloads. Keep all API keys in local configuration files and never commit them to the repository.

## Choose a Chapter

| Chapter | Project & Experiments | Core Practice | Requirements |
| --- | --- | --- | --- |
| Chapter 1 Understanding Agents | [Travel Assistant Starter](../../../code/chapter01/README.md) | Build a Travel Assistant and continuous Agent Loop from scratch | CPU + Model API |
| Chapter 2 Tools and Execution | [Tools and Plugins](../../../code/chapter02/README.md) | Build an Agent Harness with local tools, MCP, and Skills | CPU + Model/Search/Map API |
| Chapter 3 Understanding Context | [Context Management](../../../code/chapter03/README.md) | Multi-turn state, budgets, compression lookup, KV/prefix caching | CPU + Model API (local cache experiments) |
| Chapter 4 Knowledge and Memory | [Retrieval and Memory](../../../code/chapter04/README.md) | Hybrid RAG retrieval/reranking and cross-session preference memory | CPU + Model API (local retrieval model) |
| Chapter 5 Agent Memory | [Feya Personal Assistant](../../../code/chapter05/README.md) | Temporal memory versioning, source lookup, and memory-writer SFT | CPU + Model API (GPU for Exp 5-5) |
| Chapter 6 Multi-Agent Collaboration | [Gudang's Kitchen](../../../code/chapter06/README.md) | Multi-role orchestration for automated short-film creation | CPU + Text & Image/Video API |
| Chapter 7 Self-Evolving Agents | [Lantern Town](../../../code/chapter07/README.md) | Experience accumulation and skill evolution in an interactive town | CPU + Model API |
| Chapter 8 Agentic RL | [E-Commerce After-Sales Assistant](../../../code/chapter08/README.md) | Calculator GRPO loop, simulated returns env, and GiGPO training | Linux GPU (CPU for env inspection) |
| Chapter 9 Embodied Agents | [Robot Snack Shop](../../../code/chapter09/README.md) | Dual-arm robot multi-view perception, VLA training, closed-loop control | GPU training + local simulation |
| Chapter 10 Agent Infra | [Agent Workbench](../../../code/chapter10/README.md) | Browser-visible sandbox computer, durable execution, scheduling, budgets | Docker sandbox + Model API |

## Cloud Compute

### AutoDL Image

For experiments requiring GPUs or complex dependency stacks, you can use the companion AutoDL public image directly, or set up environments independently on a local machine or another cloud provider.

- **Public Image Entry**: [AutoDL Public Image (Coming Soon)](#)
- **Environment Guide & Diagnostics**: See the [AutoDL Environment Guide](../../../deployment/autodl/README.md)
- **Coverage**: Pre-packages CPU and API environments, GPU training environment archives for Chapters 5, 8, and 9, and shared experiment materials. The image does not include Docker, the Chapter 10 sandbox environment, or the Chapter 9 physics simulation and interactive rendering stack — run those chapters using their local or standalone guides.

The public image URL will be added once verification on fresh instances completes. Check each chapter's hardware and dependency requirements before starting.

### AMD Compute Support (Radeon Cloud + Token Factory)

- **Illustrated Guide**: See [AMD Radeon Cloud Compute & Model Guide](amd.md)
- **One-Click Template**: Launch from the [Radeon Cloud Gallery](https://developer.amd.com.cn/radeon/gallery?source=91kadjjnI) to open [`deployment/amd/quickstart.ipynb`](../../../deployment/amd/quickstart.ipynb)
- **Chapter Support**: See the [Chapter & Experiment Coverage table](amd.md#chapter--experiment-coverage)
