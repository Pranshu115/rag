from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Any

import evaluate
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from deepeval import evaluate as deepeval_evaluate
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_precision,
)
from ragas import evaluate as ragas_evaluate
from datasets import Dataset

from .data_loader import QAPair


ROUGE = evaluate.load("rouge")
BLEU = evaluate.load("bleu")


@dataclass
class PipelineExampleResult:
    question: str
    reference_answer: str
    generated_answer: str
    contexts: List[str]


@dataclass
class PipelineMetrics:
    rouge_l: float
    bleu: float
    ragas_answer_relevancy: float
    ragas_faithfulness: float
    ragas_context_precision: float
    deepeval_answer_relevancy: float
    deepeval_faithfulness: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_traditional_metrics(
    references: List[str],
    predictions: List[str],
) -> Dict[str, float]:
    rouge_scores = ROUGE.compute(
        predictions=predictions,
        references=references,
        use_stemmer=True,
    )
    bleu_scores = BLEU.compute(
        predictions=predictions,
        references=[[r] for r in references],
    )
    return {
        "rouge_l": float(rouge_scores["rougeL"]),
        "bleu": float(bleu_scores["bleu"]),
    }


def compute_ragas_metrics(
    examples: List[PipelineExampleResult],
) -> Dict[str, float]:
    dataset_dict = {
        "question": [e.question for e in examples],
        "answer": [e.generated_answer for e in examples],
        "contexts": [e.contexts for e in examples],
        "ground_truth": [e.reference_answer for e in examples],
    }
    hf_ds = Dataset.from_dict(dataset_dict)

    result = ragas_evaluate(
        hf_ds,
        metrics=[
            answer_relevancy,
            faithfulness,
            context_precision,
        ],
    )
    return {
        "ragas_answer_relevancy": float(result["answer_relevancy"]),
        "ragas_faithfulness": float(result["faithfulness"]),
        "ragas_context_precision": float(result["context_precision"]),
    }


def compute_deepeval_metrics(
    examples: List[PipelineExampleResult],
) -> Dict[str, float]:
    # Configure DeepEval metrics; they will internally call an LLM (e.g. OpenAI) via env vars.
    answer_rel_metric = AnswerRelevancyMetric()
    faithfulness_metric = FaithfulnessMetric()

    test_cases: List[LLMTestCase] = []
    for e in examples:
        test_cases.append(
            LLMTestCase(
                input=e.question,
                actual_output=e.generated_answer,
                context="\n\n".join(e.contexts),
                expected_output=e.reference_answer,
            )
        )

    deepeval_results = deepeval_evaluate(
        test_cases,
        metrics=[answer_rel_metric, faithfulness_metric],
        raise_exceptions=False,
        print_results=False,
    )

    rel_scores: List[float] = []
    faith_scores: List[float] = []

    for r in deepeval_results:
        # Each result contains metric_name -> score; we aggregate by metric name.
        for metric_name, score in r.scores.items():
            if "Answer Relevancy" in metric_name:
                rel_scores.append(float(score))
            elif "Faithfulness" in metric_name:
                faith_scores.append(float(score))

    deepeval_answer_relevancy = float(sum(rel_scores) / len(rel_scores)) if rel_scores else 0.0
    deepeval_faithfulness = float(sum(faith_scores) / len(faith_scores)) if faith_scores else 0.0

    return {
        "deepeval_answer_relevancy": deepeval_answer_relevancy,
        "deepeval_faithfulness": deepeval_faithfulness,
    }


def evaluate_pipeline_on_dataset(
    name: str,
    qa_dataset: List[QAPair],
    pipeline,
) -> PipelineMetrics:
    """
    Run a pipeline over the dataset and compute all metrics.
    """
    references: List[str] = []
    predictions: List[str] = []
    examples: List[PipelineExampleResult] = []

    for qa in qa_dataset:
        result = pipeline.run(qa.question)
        references.append(qa.answer)
        predictions.append(result.answer)
        examples.append(
            PipelineExampleResult(
                question=qa.question,
                reference_answer=qa.answer,
                generated_answer=result.answer,
                contexts=result.contexts,
            )
        )

    traditional = compute_traditional_metrics(references, predictions)
    ragas_res = compute_ragas_metrics(examples)
    deepeval_res = compute_deepeval_metrics(examples)

    return PipelineMetrics(
        rouge_l=traditional["rouge_l"],
        bleu=traditional["bleu"],
        ragas_answer_relevancy=ragas_res["ragas_answer_relevancy"],
        ragas_faithfulness=ragas_res["ragas_faithfulness"],
        ragas_context_precision=ragas_res["ragas_context_precision"],
        deepeval_answer_relevancy=deepeval_res["deepeval_answer_relevancy"],
        deepeval_faithfulness=deepeval_res["deepeval_faithfulness"],
    )

