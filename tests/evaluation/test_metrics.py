import math
import pytest

from incident_intelligence.evaluation import (
    RetrievalReport,
    evaluate_retrieval_batch,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_precision_and_recall_at_k():
    retrieved = ["INC-1001", "RB-2001", "ADR-3002", "INC-1002"]
    relevant = {"INC-1001", "ADR-3002"}

    assert precision_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)


def test_mrr_and_ndcg():
    relevant = {"INC-1001"}
    assert mean_reciprocal_rank(["RB-2001", "INC-1001", "ADR-3002"], relevant) == pytest.approx(0.5)
    assert mean_reciprocal_rank(["RB-2001"], relevant) == 0.0
    assert ndcg_at_k(["INC-1001", "RB-2001"], relevant, k=2) == pytest.approx(1.0)
    expected_rank2 = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
    assert ndcg_at_k(["RB-2001", "INC-1001"], relevant, k=2) == pytest.approx(expected_rank2)


def test_evaluate_retrieval_batch():
    samples = [
        (["INC-1001", "RB-2001"], {"INC-1001"}),
        (["RB-2001", "INC-1002"], {"INC-1002"}),
    ]
    report = evaluate_retrieval_batch(samples, k=2)
    assert isinstance(report, RetrievalReport)
    assert report.queries_evaluated == 2
    assert report.precision_at_k == pytest.approx(0.5)
    assert report.recall_at_k == pytest.approx(1.0)
    assert report.mrr == pytest.approx(0.75)


def test_invalid_k_raises():
    with pytest.raises(ValueError):
        precision_at_k(["INC-1001"], {"INC-1001"}, k=0)
