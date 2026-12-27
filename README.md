# GAIA LangGraph Agent

A tool-using AI agent built in Python for the final project of the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/en/unit4/hands-on). It answers research and reasoning questions, processes selected file attachments, and records execution metrics for evaluation.

The project started with **smolagents** and evolved into a **LangGraph** implementation to gain more control over tool selection, repeated calls, execution limits and error handling.

[Hugging Face Space](https://huggingface.co/spaces/shreya-ds/gaia-langgraph-agent)

## Architecture

The agent uses rule-based task classification to choose a suitable workflow before asking the language model to solve a question. Each graph receives only the tools it needs.

```mermaid
flowchart TD
    Q["GAIA question + optional attachment"] --> C{"Task classifier"}
    C -->|Wikipedia table| W["Wikipedia graph"]
    C -->|Web research| R["Web research graph"]
    C -->|Local reasoning| L["Local reasoning graph"]
    C -->|Attachment| P{"Supported file?"}
    C -->|Video| U["Unsupported"]
    P -->|Python, Excel, MP3| A["Prepare attachment content"]
    P -->|Other formats| U
    A --> R
    W --> E["Answer + execution metrics"]
    R --> E
    L --> E
    U --> E
    E --> S["Evaluation CSV"]
    S --> B["Optional official scoring"]
```

| Workflow | How it operates |
| --- | --- |
| Wikipedia | Retrieves tables from a named Wikipedia article section. |
| Web research | Uses Tavily search and reads relevant webpages, including links to original sources. |
| Local reasoning | Uses deterministic Python logic for recognized operation-table problems; otherwise calls Gemini without tools. Reversed questions are preprocessed before reasoning. |
| Attachment | Prepares Python source, Excel data or an audio transcript and passes it to the web/research graph. |
| Unsupported | Records video and unsupported attachment types (including images) without trying to answer them. |

### How the research graph works

```mermaid
flowchart TD
    S([START]) --> M["Agent: Gemini with selected tools"]
    M --> D{"Tool calls requested?"}
    D -->|No| E([END])
    D -->|Yes| T["Tools: execute or reuse cached result"]
    T --> B{"Tool request limit reached?"}
    B -->|No| M
    B -->|Yes| F["Finalize: Gemini without tools"]
    F --> E
```

LangGraph maintains a shared message history containing the question, model messages, tool requests and tool results. The model chooses which available tool to request, while Python executes it and returns the result to the model.

A per-question cache uses the tool name and arguments as its key. If the same request is made again, the agent reuses the cached result with the new tool-call ID. The graph checks its request budget after each batch: three identical requests or five total requests trigger the finalization node. Finalization uses the unbound model so that no further tools can be requested. A separate recursion limit provides another safeguard.

### Attachment processing

- **Python (.py):** Reads the source code as text instead of executing an unknown program.
- **Excel (.xlsx):** Uses openpyxl and Decimal for structured numeric calculations.
- **Audio (.mp3):** Uses a local Whisper model to transcribe audio. A content-based cache avoids repeating transcription for the same file.

## Tech stack

- **Python** — orchestration, parsing, deterministic reasoning and evaluation
- **LangGraph / LangChain** — stateful workflows, message handling and tool execution
- **Gemini (gemini-3.1-flash-lite)** — language model used in the project
- **smolagents** — original prototype and reusable tool implementations
- **Tavily, Wikipedia API, Requests and Beautiful Soup** — web research and extraction
- **Whisper, PyTorch, openpyxl and pandas** — attachment processing and evaluation analysis
- **Google Colab and Hugging Face** — development, benchmark access and submission

## Project structure

```text
gaia-langgraph-agent/
├── GAIA_Agent_Final.ipynb  # Setup, routing, evaluation and optional submission
├── langgraph_agent.py      # Graph construction, tool caching and execution
├── gaia_utils.py           # GAIA question loading and task classification
├── tools.py                # Research, parsing and deterministic helpers
├── attachment_utils.py     # File preparation
├── evaluation.py           # Batch evaluation and CSV recording
├── smol_agent.py           # Original smolagents implementation
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting started

This implementation was developed for Google Colab. Some modules use Colab-specific APIs and paths, so a standalone local Python application is not provided.

1. Open `GAIA_Agent_Final.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run the dependency installation cell. The notebook includes the package installation command; alternatively, install the packages listed in `requirements.txt` in the Colab environment. Whisper also needs FFmpeg (typically available in Colab).
3. In **Section 2**, set `GITHUB_REPO_URL` to this repository's HTTPS clone URL, or upload the six Python modules into `/content/gaia_agent` if using a private repository. Run the project setup cell.
4. Open Colab's **Secrets** panel and add `GEMINI_API_KEY` and `TAVILY_KEY`. Grant notebook access to both secrets. Never paste API keys into the source code.
5. Authenticate with Hugging Face when prompted, using an account authorized to access the [GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA). This is required for benchmark attachments.
6. Run the remaining setup cells to load questions, initialize the three graphs, and load Whisper.

### Run an evaluation

In Section 7, set `RUN_NEW_EVALUATION = True` and execute the evaluation cell. It processes the questions in batches, writes results incrementally, and waits between tasks to reduce rate-limit failures. Leave the flag disabled if you only want to review an existing CSV.

The evaluation captures status, answer, latency, reported token usage, tool requests and errors. Tool request counts can include cache hits; they are not necessarily counts of external API calls. Measured agent latency excludes attachment preparation and artificial pacing.

### Submit results (optional)

The scoring workflow is disabled by default. In Section 9, set `HF_USERNAME` and `AGENT_CODE_URL`, select the appropriate results CSV, and enable `RUN_SUBMISSION` only when you intend to submit. The scorer determines correctness independently of the agent's execution status.

## Results

The official course scorer returned the following result for the submitted 20-question evaluation:

| Metric | Result |
| --- | ---: |
| Total questions | 20 |
| Correct answers | 12 |
| Accuracy | **60%** |

The submission included unsupported questions. This score is for the course's 20-question evaluation, not the entire GAIA benchmark.

## Limitations

- Image and video tasks are not supported.
- Research quality depends on search coverage, webpage access and model reasoning; correct-looking answers are not always correct.
- Historical questions may need archived sources, and some publishers block automated page access.
- Gemini free-tier quotas and temporary service errors can affect reproducibility.
- The classifier and deterministic solvers are intentionally simple and may not generalize to all questions.
- The request budget is checked after tool batches, so a batch can exceed the threshold. A retry may repeat work from a failed graph execution.

## Data and security

API credentials, raw benchmark attachments, transcript caches, evaluation CSVs and private backups are intentionally excluded from version control. Benchmark access should be obtained through the official course and dataset channels rather than by redistributing the files.

## What I learned

This project was a hands-on introduction to agentic systems: tool calling, message state, graph-based orchestration, the trade-off between model autonomy and deterministic control, failure handling, and measuring agent performance. The goal was to learn the architecture and evaluate improvements, rather than pursue the highest possible benchmark score.
