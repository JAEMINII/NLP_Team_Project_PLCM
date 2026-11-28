"""Y1: a train-human-only, additive-one bigram language model.

The caller supplies one full token sequence per article.  No tokenization,
punctuation removal, stop-word removal, sampling, or dataset loading occurs here.
``fit`` must receive TRAIN HUMAN articles only; validation/test articles must only
be passed to ``score``.  A scored line is treated as its own BOS/EOS sequence.

The experiment's direction is fixed: lower human-LM perplexity means more AI-like,
so the classification score is ``-nll``.  Thresholds are selected on validation
Macro F1 only, without changing that direction using validation or test results.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import sys
from typing import Iterable, Sequence


BOS = "<BOS>"
EOS = "<EOS>"
UNK = "<UNK>"
_RESERVED = frozenset((BOS, EOS, UNK))
_MAX_LOG_FLOAT = math.log(sys.float_info.max)


def _tokens(sequence: Iterable[str]) -> list[str]:
    if isinstance(sequence, (str, bytes)):
        raise TypeError("Expected a token sequence, not a raw text string.")
    result = list(sequence)
    for token in result:
        if not isinstance(token, str):
            raise TypeError("Every token must be a string.")
        if token in _RESERVED:
            raise ValueError(f"Input token collides with reserved LM token {token!r}.")
    return result


class BigramLanguageModel:
    """Laplace-smoothed article bigrams with a fixed training vocabulary.

    BOS occurs as a context only.  The target vocabulary contains all observed
    train-human tokens plus EOS and UNK.  There is no rare-word replacement:
    unseen scoring tokens map to UNK, whose probabilities come from smoothing.
    ``nll`` averages natural-log losses over len(tokens) + 1 predictions, including
    EOS.  ``n_tokens`` and ``oov_rate`` exclude the added boundary symbols.

    This API cannot inspect document provenance; the caller is responsible for
    filtering both the training split and the human label before calling fit.
    """

    def __init__(self) -> None:
        self._fitted = False

    def fit(self, train_human_documents: Iterable[Iterable[str]]) -> "BigramLanguageModel":
        """Replace model state using only the supplied train-human articles."""
        if isinstance(train_human_documents, (str, bytes)):
            raise TypeError("Expected an iterable of article token sequences.")
        vocabulary: set[str] = set()
        bigrams: Counter[tuple[str, str]] = Counter()
        contexts: Counter[str] = Counter()
        corpus_hash = hashlib.sha256()
        document_count = token_count = empty_count = 0
        for sequence in train_human_documents:
            tokens = _tokens(sequence)
            # A length-framed, ordered fingerprint is reproducible and does not
            # write the training articles or vocabulary to the result metadata.
            encoded = json.dumps(tokens, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            corpus_hash.update(len(encoded).to_bytes(8, "big"))
            corpus_hash.update(encoded)
            document_count += 1
            token_count += len(tokens)
            empty_count += not tokens
            vocabulary.update(tokens)
            previous = BOS
            for target in [*tokens, EOS]:
                bigrams[(previous, target)] += 1
                contexts[previous] += 1
                previous = target
        if document_count == 0:
            raise ValueError("At least one train-human article is required.")

        vocabulary.update((EOS, UNK))
        self.vocabulary_ = frozenset(vocabulary)
        self.bigram_counts_ = bigrams
        self.context_counts_ = contexts
        self.training_documents_ = document_count
        self.training_tokens_ = token_count
        self.empty_training_documents_ = empty_count
        self.training_corpus_sha256_ = corpus_hash.hexdigest()
        self._fitted = True
        return self

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit(train_human_documents) before scoring.")

    def _map(self, token: str) -> str:
        return token if token in self.vocabulary_ else UNK

    def probability(self, context: str, target: str) -> float:
        """Return P(target | context), mapping unknown words to UNK.

        This inspection method allows BOS as context and EOS/UNK as targets.
        BOS is never a predicted outcome, so requesting it as target is invalid.
        """
        self._require_fitted()
        if not isinstance(context, str) or not isinstance(target, str):
            raise TypeError("Context and target must be strings.")
        if target == BOS:
            raise ValueError("BOS is only a context, never a prediction target.")
        context = BOS if context == BOS else self._map(context)
        target = self._map(target)
        return (self.bigram_counts_[(context, target)] + 1.0) / (
            self.context_counts_[context] + len(self.vocabulary_)
        )

    def score(self, tokens: Iterable[str]) -> dict[str, float | int | bool]:
        """Score an article or line without updating any training state.

        Empty input is valid: it scores the BOS -> EOS event, reports zero input
        tokens/OOV rate, and sets ``empty=True`` for caller policy and reporting.
        Perplexity alone is capped to the largest finite float if exponentiation
        would overflow; unmodified mean NLL remains the classification basis.
        """
        self._require_fitted()
        raw = _tokens(tokens)
        mapped = [self._map(token) for token in raw]
        oov = sum(token not in self.vocabulary_ for token in raw)
        losses = []
        previous = BOS
        vocab_size = len(self.vocabulary_)
        for target in [*mapped, EOS]:
            # Difference of logs avoids constructing tiny probabilities first.
            losses.append(
                math.log(self.context_counts_[previous] + vocab_size)
                - math.log(self.bigram_counts_[(previous, target)] + 1)
            )
            previous = target
        nll = math.fsum(losses) / len(losses)
        capped = nll > _MAX_LOG_FLOAT
        return {
            "nll": nll,
            "ppl": sys.float_info.max if capped else math.exp(nll),
            "ppl_capped": capped,
            "ai_score": -nll,
            "oov_rate": oov / len(raw) if raw else 0.0,
            "n_tokens": len(raw),
            "n_predictions": len(losses),
            "empty": not raw,
        }

    def metadata(self) -> dict[str, object]:
        """Return JSON-safe settings and fingerprints, with no article contents."""
        self._require_fitted()
        encoded_vocabulary = json.dumps(
            sorted(self.vocabulary_), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        return {
            "model": "additive_one_bigram",
            "alpha": 1.0,
            "fit_data_contract": "TRAIN HUMAN articles only; caller must enforce provenance",
            "training_documents": self.training_documents_,
            "training_tokens": self.training_tokens_,
            "empty_training_documents": self.empty_training_documents_,
            "vocabulary_size": len(self.vocabulary_),
            "observed_token_types": len(self.vocabulary_) - 2,
            "observed_bigram_types": len(self.bigram_counts_),
            "prediction_events": sum(self.bigram_counts_.values()),
            "bos": BOS,
            "eos": EOS,
            "unk": UNK,
            "bos_in_target_vocabulary": False,
            "rare_word_replacement": False,
            "oov_mapping": "map unseen tokens to UNK without updating vocabulary or counts",
            "log_base": "e",
            "nll_denominator": "number of input tokens + 1 (EOS)",
            "classification_score": "-mean_nll; higher means more AI-like",
            "direction_assumption": "lower human-LM perplexity is more AI-like; fixed in advance",
            "vocabulary_sha256": hashlib.sha256(encoded_vocabulary).hexdigest(),
            "training_corpus_sha256": self.training_corpus_sha256_,
            "training_corpus_fingerprint": "SHA256 of ordered, length-framed UTF-8 JSON token lists",
        }


def _scores(values: Iterable[float]) -> list[float]:
    result = [float(value) for value in values]
    if any(not math.isfinite(value) for value in result):
        raise ValueError("All classification scores must be finite.")
    return result


def predict(scores: Iterable[float], threshold: float) -> list[int]:
    """Predict AI=1 iff score >= threshold; scores must be -mean_nll."""
    threshold = float(threshold)
    if math.isnan(threshold):
        raise ValueError("Threshold must not be NaN.")
    return [int(value >= threshold) for value in _scores(scores)]


def _binary_metrics(labels: Sequence[int], predictions: Sequence[int]) -> dict[str, object]:
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    return _metrics_from_counts(tn, fp, fn, tp)


def _metrics_from_counts(tn: int, fp: int, fn: int, tp: int) -> dict[str, object]:

    def divide(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    f1_human = divide(2 * tn, 2 * tn + fp + fn)
    f1_ai = divide(2 * tp, 2 * tp + fp + fn)
    return {
        "n_samples": tn + fp + fn + tp,
        "accuracy": (tn + tp) / (tn + fp + fn + tp),
        "macro_f1": (f1_human + f1_ai) / 2,
        "f1_human": f1_human,
        "f1_ai": f1_ai,
        "precision_ai": divide(tp, tp + fp),
        "recall_ai": divide(tp, tp + fn),
        "support_human": tn + fp,
        "support_ai": tp + fn,
        "predicted_ai": tp + fp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "confusion_matrix_labels": [0, 1],
        "zero_division": 0,
    }


def select_threshold(labels: Iterable[int], scores: Iterable[float]) -> dict[str, object]:
    """Select a validation-only Macro F1 threshold, keeping score direction fixed.

    Candidates include every distinct score, representable adjacent midpoint,
    and the next floating-point values beyond the score range.  AI=1 uses >=.
    Equal best Macro F1 values select the highest threshold deterministically.
    Sorting followed by a cumulative confusion-matrix sweep costs O(n log n),
    rather than rescoring all n validation rows at each threshold.
    Labels are evaluated over the fixed class set [human=0, AI=1].  No test data
    or test label should be passed to this function.
    """
    label_values = list(labels)
    score_values = _scores(scores)
    if not label_values or len(label_values) != len(score_values):
        raise ValueError("Validation labels/scores must be nonempty and equally sized.")
    if any(value not in (0, 1) for value in label_values):
        raise ValueError("Validation labels must be 0 (human) or 1 (AI).")
    label_values = [int(value) for value in label_values]
    distinct = sorted(set(score_values))
    candidates = set(distinct)
    candidates.add(math.nextafter(distinct[0], -math.inf))
    candidates.add(math.nextafter(distinct[-1], math.inf))
    for left, right in zip(distinct, distinct[1:]):
        midpoint = left / 2.0 + right / 2.0
        if left < midpoint < right:
            candidates.add(midpoint)

    best_threshold = None
    best_metrics = None
    best_macro_f1 = -1.0
    ordered = sorted(zip(score_values, label_values), reverse=True)
    tn = label_values.count(0)
    fn = len(label_values) - tn
    fp = tp = pointer = 0
    # At the first threshold all predictions start at human. Moving down the
    # sorted candidates adds each observation once, including a whole score tie
    # before evaluating that threshold, exactly matching the inclusive >= rule.
    for threshold in sorted(candidates, reverse=True):
        while pointer < len(ordered) and ordered[pointer][0] >= threshold:
            label = ordered[pointer][1]
            if label == 1:
                fn -= 1
                tp += 1
            else:
                tn -= 1
                fp += 1
            pointer += 1
        metrics = _metrics_from_counts(tn, fp, fn, tp)
        macro_f1 = float(metrics["macro_f1"])
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_threshold, best_metrics = threshold, metrics
    assert best_threshold is not None and best_metrics is not None
    return {
        "threshold": best_threshold,
        "val_metrics": best_metrics,
        "n_candidates": len(candidates),
        "selection_split": "validation (caller supplied)",
        "selection_metric": "macro_f1 over fixed labels [0, 1]",
        "tie_break": "highest threshold among equal Macro F1 values",
        "decision_rule": "AI=1 iff -mean_nll >= threshold",
        "direction_assumption": "lower human-LM perplexity is more AI-like; never reversed",
        "search_algorithm": "O(n log n) sorted cumulative confusion-matrix sweep; exhaustive candidate-equivalent",
    }


def self_check() -> dict[str, object]:
    """Small analytic checks; no real corpus, tokenization, or experiment fitting.

    Train articles [a,b] and [a] imply target vocabulary {a,b,EOS,UNK}:
    P(a|BOS)=3/6, P(b|a)=2/6, P(EOS|b)=2/5, and P(UNK|BOS)=1/6.
    Their exact values and row normalization check the boundary/denominator
    choices.  A held-out-only token must not enter model state during scoring.
    """
    lm = BigramLanguageModel().fit([["a", "b"], ["a"]])
    assert BOS not in lm.vocabulary_ and len(lm.vocabulary_) == 4
    assert math.isclose(lm.probability(BOS, "a"), 1 / 2)
    assert math.isclose(lm.probability("a", "b"), 1 / 3)
    assert math.isclose(lm.probability("b", EOS), 2 / 5)
    for context in [BOS, "a", "b", UNK, EOS, "heldout-only"]:
        assert math.isclose(sum(lm.probability(context, w) for w in lm.vocabulary_), 1.0)
    expected_nll = -math.log((1 / 2) * (1 / 3) * (2 / 5)) / 3
    assert math.isclose(float(lm.score(["a", "b"])["nll"]), expected_nll)
    before = lm.metadata()
    counts_before = (dict(lm.bigram_counts_), dict(lm.context_counts_))
    heldout = lm.score(["heldout-only"])
    assert heldout["oov_rate"] == 1.0
    assert math.isclose(float(heldout["ppl"]), math.sqrt(24))
    assert "heldout-only" not in lm.vocabulary_
    assert before == lm.metadata()
    assert counts_before == (dict(lm.bigram_counts_), dict(lm.context_counts_))
    empty = lm.score([])
    assert empty["empty"] and empty["n_tokens"] == 0 and empty["n_predictions"] == 1
    assert math.isclose(float(empty["ppl"]), 6.0)
    selected = select_threshold([0, 0, 1, 1], [-4.0, -3.0, -2.0, -1.0])
    assert selected["threshold"] == -2.0
    assert selected["val_metrics"]["macro_f1"] == 1.0
    assert predict([-4.0, -3.0, -2.0, -1.0], selected["threshold"]) == [0, 0, 1, 1]
    tied = select_threshold([0, 1], [-1.0, -1.0])
    assert tied["threshold"] > -1.0 and predict([-1.0, -1.0], tied["threshold"]) == [0, 0]
    threshold_equivalence_cases = _check_threshold_sweep()
    return {
        "passed": True,
        "threshold_equivalence_cases": threshold_equivalence_cases,
        "checks": [
            "analytic additive-one probabilities and normalized rows",
            "BOS context only and EOS included in NLL",
            "OOV mapping and held-out scoring cannot mutate training state",
            "empty input has valid EOS-only score",
            "validation Macro F1 selection and deterministic tied-score threshold",
            "cumulative threshold sweep equals exhaustive search with ties and adjacent floats",
        ],
    }


def _check_threshold_sweep() -> int:
    """Compare against actual exhaustive predictions, not another sweep.

    Exhausting every binary label assignment of small score grids exercises
    class imbalance, single-class inputs, duplicate scores, equal best F1,
    rounded scores, and intervals with no representable floating-point midpoint.
    """
    from itertools import product

    grids = [
        [-3.0, -3.0, -2.0, -1.0],
        [-1.0, -1.0, -1.0],
        [round(-1.004, 2), round(-1.003, 2), round(-0.996, 2), -0.99],
        [-1.0, math.nextafter(-1.0, math.inf), -0.5, 0.0],
        [-0.0, math.nextafter(0.0, math.inf), math.nextafter(0.0, -math.inf)],
    ]
    checked = 0
    for values in grids:
        unique = sorted(set(values))
        candidates = unique + [math.nextafter(unique[0], -math.inf),
                               math.nextafter(unique[-1], math.inf)]
        for left, right in zip(unique, unique[1:]):
            middle = left / 2.0 + right / 2.0
            if left < middle < right:
                candidates.append(middle)
        candidates = sorted(set(candidates), reverse=True)
        for labels in product((0, 1), repeat=len(values)):
            exhaustive = []
            for threshold in candidates:
                predictions = [int(value >= threshold) for value in values]
                # The independent baseline enumerates both classes directly.
                f1 = []
                for label in (0, 1):
                    tp = sum(y == label and p == label for y, p in zip(labels, predictions))
                    fp = sum(y != label and p == label for y, p in zip(labels, predictions))
                    fn = sum(y == label and p != label for y, p in zip(labels, predictions))
                    denominator = 2 * tp + fp + fn
                    f1.append(2 * tp / denominator if denominator else 0.0)
                exhaustive.append(((f1[0] + f1[1]) / 2.0, threshold))
            expected_f1, expected_threshold = max(exhaustive)
            actual = select_threshold(labels, values)
            assert actual["threshold"] == expected_threshold
            assert actual["val_metrics"]["macro_f1"] == expected_f1
            assert actual["n_candidates"] == len(candidates)
            checked += 1
    return checked


if __name__ == "__main__":
    print(json.dumps(self_check(), ensure_ascii=False, indent=2))
