"""Tests for classification, generation, and latency metrics."""

import numpy as np
import pytest

from evalforge.metrics.base import validate_inputs
from evalforge.metrics.classification import accuracy, precision, recall, f1_score, auc_roc
from evalforge.metrics.generation import bleu_score, rouge_l


class TestValidateInputs:
    def test_valid_arrays(self):
        y_true, y_pred = validate_inputs(np.array([1, 0]), np.array([1, 1]))
        assert len(y_true) == 2

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="Shape mismatch"):
            validate_inputs(np.array([1, 0, 1]), np.array([1, 0]))

    def test_empty_arrays_raise(self):
        with pytest.raises(ValueError, match="empty"):
            validate_inputs(np.array([]), np.array([]))


class TestAccuracy:
    def test_perfect(self):
        assert accuracy(np.array([0, 1, 1, 0]), np.array([0, 1, 1, 0])) == 1.0

    def test_zero(self):
        assert accuracy(np.array([0, 0, 0]), np.array([1, 1, 1])) == 0.0

    def test_partial(self):
        result = accuracy(np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0]))
        assert result == pytest.approx(0.75)


class TestPrecisionRecallF1:
    def test_perfect_scores(self):
        y = np.array([0, 1, 2, 0, 1, 2])
        assert precision(y, y) == pytest.approx(1.0)
        assert recall(y, y) == pytest.approx(1.0)
        assert f1_score(y, y) == pytest.approx(1.0)

    def test_binary_precision(self):
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([1, 0, 1, 0])
        p = precision(y_true, y_pred)
        assert 0.0 < p < 1.0

    def test_f1_is_harmonic_mean(self):
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 0, 1, 0, 1])
        p = precision(y_true, y_pred)
        r = recall(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        expected = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        assert f1 == pytest.approx(expected)


class TestAUCROC:
    def test_perfect_separation(self):
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        assert auc_roc(y_true, y_scores) == pytest.approx(1.0)

    def test_random_is_around_half(self):
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=1000)
        y_scores = rng.random(size=1000)
        auc = auc_roc(y_true, y_scores)
        assert 0.4 < auc < 0.6


class TestBLEU:
    def test_identical_strings(self):
        refs = np.array(["the cat sat on the mat"])
        hyps = np.array(["the cat sat on the mat"])
        assert bleu_score(refs, hyps) == pytest.approx(1.0)

    def test_completely_different(self):
        refs = np.array(["the cat sat on the mat"])
        hyps = np.array(["dogs run in the park fast"])
        score = bleu_score(refs, hyps)
        assert score < 0.3


class TestROUGEL:
    def test_identical(self):
        refs = np.array(["the cat sat on the mat"])
        hyps = np.array(["the cat sat on the mat"])
        assert rouge_l(refs, hyps) == pytest.approx(1.0)

    def test_partial_overlap(self):
        refs = np.array(["the cat sat on the mat"])
        hyps = np.array(["the cat on mat"])
        score = rouge_l(refs, hyps)
        assert 0.0 < score < 1.0

    def test_no_overlap(self):
        refs = np.array(["hello world"])
        hyps = np.array(["foo bar"])
        assert rouge_l(refs, hyps) == pytest.approx(0.0)
