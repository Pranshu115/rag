## RAG Pipelines and Evaluation Project

This project implements **three progressively complex RAG (Retrieval-Augmented Generation) pipelines** and evaluates them using both **traditional NLP metrics (ROUGE/BLEU)** and **modern LLM-based metrics (Ragas and DeepEval)**.

You can submit this repository as your assignment once you have:
- Installed dependencies
- Set your LLM API key
- Run the evaluation script and saved the results

### 1. Project Structure

- `requirements.txt` – Python dependencies.
- `data/knowledge_base.txt` – Text corpus used as the knowledge base.
- `data/qa_dataset.jsonl` – Small QA dataset for evaluation.
- `src/data_loader.py` – Utilities to load and prepare data.
- `src/rag_pipelines.py` – Implementations of three RAG pipelines:
  - **Pipeline 1 (Baseline)** – Simple retrieval + generation.
  - **Pipeline 2 (Improved)** – Better chunking and retriever, multi-document context.
  - **Pipeline 3 (Advanced)** – Hybrid / ensemble retrieval with reranking-style behavior.
- `src/evaluation.py` – Metric computation (ROUGE, BLEU, Ragas, DeepEval).
- `src/run_experiments.py` – Orchestrates running all pipelines and saving/printing metrics.

### 2. Setup

#### 2.1. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate  # on macOS / Linux
# .venv\Scripts\activate   # on Windows
```

#### 2.2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure LLM Access

The RAG pipelines and the LLM-based metrics (Ragas, DeepEval) require access to a chat model such as OpenAI GPT.

Set your API key in the environment (example with OpenAI):

```bash
export OPENAI_API_KEY="sk-..."  # macOS / Linux
# setx OPENAI_API_KEY "sk-..."  # Windows (PowerShell)
```

By default, the code uses `gpt-4o-mini` via the `openai` / `langchain` wrappers. You can change the model name in `src/rag_pipelines.py` and `src/evaluation.py` if needed.

### 4. How to Run the Assignment

Run all three RAG pipelines and evaluate them:

```bash
python -m src.run_experiments
```

This will:
- Build the three RAG pipelines over the provided `knowledge_base.txt`.
- Generate answers for each question in `qa_dataset.jsonl`.
- Compute **ROUGE-L** and **BLEU** for each pipeline.
- Compute **Ragas** metrics (e.g., answer relevancy, faithfulness, context precision).
- Compute **DeepEval** metrics for RAG (answer correctness, faithfulness, etc.).
- Print a comparison table to the console and optionally save results to `results/metrics.json`.

### 5. What You Can Explain in Your Report

In your written report or submission, you can:

- **Describe the three RAG pipelines**:
  - What changes from Pipeline 1 → 2 → 3 (retriever quality, chunking, ensemble retrieval, etc.).
- **Show metric results**:
  - Traditional: ROUGE-L, BLEU per pipeline.
  - LLM-based: Ragas and DeepEval metrics per pipeline.
- **Analyse trade-offs**:
  - When traditional metrics disagree with LLM-based ones.
  - How retrieval quality vs. generation quality affects scores.

### 6. Notes

- The included dataset is intentionally small so that the scripts run quickly and are easy to inspect.
- You are free to **extend** the knowledge base or QA dataset, or **swap in different LLMs** (e.g., local models via other providers), as long as the three pipelines and evaluation components remain conceptually the same.

