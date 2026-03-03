from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from .data_loader import load_qa_dataset
from .rag_pipelines import build_all_pipelines
from .evaluation import evaluate_pipeline_on_dataset


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    qa_dataset = load_qa_dataset()
    pipelines = build_all_pipelines()

    all_metrics = {}

    for name, pipeline in pipelines.items():
        print(f"\n=== Evaluating pipeline: {name} ===")
        metrics = evaluate_pipeline_on_dataset(name, qa_dataset, pipeline)
        all_metrics[name] = metrics.to_dict()

        print(f"ROUGE-L: {metrics.rouge_l:.4f}")
        print(f"BLEU:    {metrics.bleu:.4f}")
        print(f"Ragas - answer relevancy:   {metrics.ragas_answer_relevancy:.4f}")
        print(f"Ragas - faithfulness:       {metrics.ragas_faithfulness:.4f}")
        print(f"Ragas - context precision:  {metrics.ragas_context_precision:.4f}")
        print(f"DeepEval - answer relevancy:{metrics.deepeval_answer_relevancy:.4f}")
        print(f"DeepEval - faithfulness:    {metrics.deepeval_faithfulness:.4f}")

    # Save metrics to disk for the report / submission
    out_path = RESULTS_DIR / "metrics.json"
    out_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"\nAll metrics written to {out_path}")

    # Nicely formatted comparison table
    print("\n=== Pipeline Comparison (ROUGE-L / BLEU) ===")
    header = f"{'Pipeline':<12} {'ROUGE-L':>10} {'BLEU':>10}"
    print(header)
    print("-" * len(header))
    for name, metrics_dict in all_metrics.items():
        print(
            f"{name:<12} "
            f"{metrics_dict['rouge_l']:>10.4f} "
            f"{metrics_dict['bleu']:>10.4f}"
        )


if __name__ == "__main__":
    main()

