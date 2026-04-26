"""Answer correctness evaluation."""

from typing import List, Tuple


def evaluate_answer(answer: str, expected_keywords: List[str]) -> bool:
    """
    Check if answer contains expected keywords.

    Args:
        answer: Generated answer text
        expected_keywords: List of keywords that should appear

    Returns:
        True if all keywords found
    """
    answer_lower = answer.lower()
    return all(keyword.lower() in answer_lower for keyword in expected_keywords)


def score_answers(
    answers: List[str],
    expected: List[Tuple[str, str]]
) -> Tuple[int, int, float]:
    """
    Score list of answers against expected keywords.

    Args:
        answers: List of generated answers
        expected: List of (question, expected_keyword) tuples

    Returns:
        Tuple of (correct_count, total_count, accuracy)
    """
    correct = 0
    total = len(answers)

    for answer, (_, keyword) in zip(answers, expected):
        if keyword.lower() in answer.lower():
            correct += 1

    accuracy = correct / total if total > 0 else 0.0
    return correct, total, accuracy


def compare_results(baseline: dict, graph_memory: dict) -> dict:
    """
    Compare baseline vs graph memory results.

    Args:
        baseline: Baseline results dict
        graph_memory: Graph memory results dict

    Returns:
        Comparison dict
    """
    return {
        "baseline_accuracy": baseline["accuracy"],
        "graph_accuracy": graph_memory["accuracy"],
        "accuracy_improvement": graph_memory["accuracy"] - baseline["accuracy"],
        "baseline_latency": baseline["avg_latency"],
        "graph_latency": graph_memory["avg_latency"],
        "latency_ratio": graph_memory["avg_latency"] / baseline["avg_latency"] if baseline["avg_latency"] > 0 else 0
    }
