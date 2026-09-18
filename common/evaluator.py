"""
Common ACOS evaluator.

Primary protocol:
- exact match on aspect/opinion strings
- per-sentence set semantics
- micro Precision / Recall / F1 over tuples

Canonical record format:
{
    "id": "restaurant_test_0001",
    "text": "...",
    "quadruples": [
        {
            "aspect": "food",          # or None for implicit aspect
            "category": "FOOD#QUALITY",
            "opinion": "excellent",    # or None for implicit opinion
            "sentiment": "positive"
        }
    ]
}

The evaluator is model-agnostic. Every model must provide a model-specific
decoder that converts its native output into the canonical format above.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import json


Quad = Tuple[Optional[str], str, Optional[str], str]

SENTIMENT_ID2LABEL = {
    0: "negative",
    1: "neutral",
    2: "positive",
}

VALID_SENTIMENTS = {"negative", "neutral", "positive"}

TYPE_ORDER = ("EA & EO", "IA & EO", "EA & IO", "IA & IO")


def _normalize_implicit(value: Any) -> Optional[str]:
    """Normalize only the implicit marker; preserve explicit strings exactly."""
    if value is None:
        return None
    if isinstance(value, str) and value.lower() == "null":
        return None
    if not isinstance(value, str):
        raise TypeError(f"Aspect/opinion must be str or None, got {type(value).__name__}.")
    return value


def _normalize_explicit_text_light(value: Any) -> Optional[str]:
    """
    Secondary-control normalization for explicit aspect/opinion strings.

    Rules:
    - keep implicit values as None;
    - lowercase explicit strings;
    - collapse all whitespace runs to a single ASCII space.

    Deliberately NOT performed:
    - punctuation rewriting/removal;
    - lexical rewriting (e.g. "can not" != "cannot");
    - stemming/lemmatization;
    - category normalization.

    This helper is used only by the secondary normalized-string evaluation.
    The primary ACOS protocol remains strict exact match on the original strings.
    """
    value = _normalize_implicit(value)
    if value is None:
        return None
    return " ".join(value.lower().split())


def _normalize_sentiment(value: Any) -> str:
    """
    Canonicalize sentiment labels.
    Accepts 0/1/2 for compatibility with existing ModernBERT outputs,
    or string labels such as positive/neutral/negative.
    """
    if isinstance(value, bool):
        raise TypeError("Boolean is not a valid sentiment.")
    if isinstance(value, int):
        if value not in SENTIMENT_ID2LABEL:
            raise ValueError(f"Unknown sentiment id: {value}")
        return SENTIMENT_ID2LABEL[value]

    if not isinstance(value, str):
        raise TypeError(f"Sentiment must be int or str, got {type(value).__name__}.")

    normalized = value.lower()
    if normalized not in VALID_SENTIMENTS:
        raise ValueError(
            f"Unknown sentiment label: {value!r}. "
            f"Expected one of {sorted(VALID_SENTIMENTS)}."
        )
    return normalized


def canonical_quadruple(q: Mapping[str, Any]) -> Quad:
    """
    Convert one canonical quadruple dict to a hashable tuple.

    Important:
    - aspect/opinion text is NOT lowercased or stripped;
      exact-match semantics are preserved.
    - category is preserved exactly.
    - implicit aspect/opinion is represented internally as None.
    """
    required = ("aspect", "category", "opinion", "sentiment")
    missing = [k for k in required if k not in q]
    if missing:
        raise KeyError(f"Missing quadruple fields: {missing}")

    aspect = _normalize_implicit(q["aspect"])
    opinion = _normalize_implicit(q["opinion"])

    category = q["category"]
    if not isinstance(category, str):
        raise TypeError(f"Category must be str, got {type(category).__name__}.")

    sentiment = _normalize_sentiment(q["sentiment"])

    return (aspect, category, opinion, sentiment)


def _canonical_quadruple_light(q: Mapping[str, Any]) -> Quad:
    """
    Secondary-control canonicalization.

    Only aspect/opinion explicit strings are normalized with:
    lowercase + whitespace collapse.

    Category and sentiment semantics are identical to the primary evaluator.
    """
    required = ("aspect", "category", "opinion", "sentiment")
    missing = [k for k in required if k not in q]
    if missing:
        raise KeyError(f"Missing quadruple fields: {missing}")

    aspect = _normalize_explicit_text_light(q["aspect"])
    opinion = _normalize_explicit_text_light(q["opinion"])

    category = q["category"]
    if not isinstance(category, str):
        raise TypeError(f"Category must be str, got {type(category).__name__}.")

    sentiment = _normalize_sentiment(q["sentiment"])

    return (aspect, category, opinion, sentiment)


def _index_records(records: Sequence[Mapping[str, Any]], name: str) -> Dict[Any, Mapping[str, Any]]:
    """Index records by id and fail loudly on duplicate/missing ids."""
    indexed: Dict[Any, Mapping[str, Any]] = {}

    for i, record in enumerate(records):
        if "id" not in record:
            raise KeyError(f"{name}[{i}] has no 'id'.")
        rid = record["id"]
        if rid in indexed:
            raise ValueError(f"Duplicate id in {name}: {rid!r}")
        if "quadruples" not in record:
            raise KeyError(f"{name}[{i}] ({rid!r}) has no 'quadruples'.")
        indexed[rid] = record

    return indexed


def _align_records(
    gold: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> List[Tuple[Any, Mapping[str, Any], Mapping[str, Any]]]:
    """
    Align by id rather than by DataFrame/list position.

    In addition to requiring the same id set, verify that the same id refers
    to the same input text in gold and predictions whenever predictions
    contain a ``text`` field. This catches upstream id/text permutation bugs
    that would otherwise pass silently.
    """
    g = _index_records(gold, "gold")
    p = _index_records(predictions, "predictions")

    gold_ids = set(g)
    pred_ids = set(p)

    if gold_ids != pred_ids:
        missing_pred = sorted(gold_ids - pred_ids, key=str)
        extra_pred = sorted(pred_ids - gold_ids, key=str)
        raise ValueError(
            "Gold/prediction ids do not match.\n"
            f"Missing prediction ids: {missing_pred[:10]}"
            f"{' ...' if len(missing_pred) > 10 else ''}\n"
            f"Extra prediction ids: {extra_pred[:10]}"
            f"{' ...' if len(extra_pred) > 10 else ''}"
        )

    # Preserve gold order for deterministic reporting.
    aligned = [(rid, g[rid], p[rid]) for rid in g]

    # Verify that the same id really refers to the same sentence.
    mismatch = [
        rid
        for rid, gr, pr in aligned
        if "text" in pr and gr.get("text") != pr.get("text")
    ]

    if mismatch:
        raise ValueError(
            f"Testo diverso per lo stesso id in {len(mismatch)} casi "
            f"(es. {mismatch[0]!r}): gold e predizioni non sono la stessa frase."
        )

    return aligned


def _quad_set(record: Mapping[str, Any]) -> set[Quad]:
    """Per-sentence set semantics, matching the existing ModernBERT evaluator."""
    return {canonical_quadruple(q) for q in record["quadruples"]}


def _quad_set_light(record: Mapping[str, Any]) -> set[Quad]:
    """
    Per-sentence set semantics for the secondary light-normalized control.
    """
    return {_canonical_quadruple_light(q) for q in record["quadruples"]}


def _project(q: Quad, level: str) -> tuple:
    a, c, o, s = q

    if level == "AO":
        return (a, o)
    if level == "ACO":
        return (a, c, o)
    if level == "ACOS":
        return (a, c, o, s)

    raise ValueError("level must be one of: 'AO', 'ACO', 'ACOS'")


def _project_set(quads: Iterable[Quad], level: str) -> set:
    return {_project(q, level) for q in quads}


def _prf_from_sets(pred_sets: Sequence[set], true_sets: Sequence[set]) -> Dict[str, Any]:
    """Micro exact-match P/R/F1 over aligned sentence-level sets."""
    if len(pred_sets) != len(true_sets):
        raise ValueError("pred_sets and true_sets must have the same length.")

    tp = sum(len(p & t) for p, t in zip(pred_sets, true_sets))
    n_pred = sum(len(p) for p in pred_sets)
    n_gold = sum(len(t) for t in true_sets)

    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "n_pred": n_pred,
        "n_gold": n_gold,
    }


def _quad_type(q: Quad) -> str:
    a, _, o, _ = q
    return f"{'IA' if a is None else 'EA'} & {'IO' if o is None else 'EO'}"


def _evaluate_breakdown(
    pred_acos: Sequence[set[Quad]],
    gold_acos: Sequence[set[Quad]],
) -> Dict[str, Dict[str, Any]]:
    """
    Breakdown by explicit/implicit structure:
    EA&EO, IA&EO, EA&IO, IA&IO.
    """
    counts = {
        t: {"tp": 0, "n_pred": 0, "n_gold": 0}
        for t in TYPE_ORDER
    }

    for pred_set, gold_set in zip(pred_acos, gold_acos):
        for q in pred_set:
            counts[_quad_type(q)]["n_pred"] += 1

        for q in gold_set:
            counts[_quad_type(q)]["n_gold"] += 1

        for q in pred_set & gold_set:
            counts[_quad_type(q)]["tp"] += 1

    out: Dict[str, Dict[str, Any]] = {}

    for t in TYPE_ORDER:
        c = counts[t]
        precision = c["tp"] / c["n_pred"] if c["n_pred"] else 0.0
        recall = c["tp"] / c["n_gold"] if c["n_gold"] else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        out[t] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            **c,
        }

    return out


def _evaluate_single_multi(
    pred_acos: Sequence[set[Quad]],
    gold_acos: Sequence[set[Quad]],
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate subsets defined by GOLD cardinality:
      - single: exactly 1 gold quadruple
      - multi:  >=2 gold quadruples
    """
    groups = {
        "single": [],
        "multi": [],
    }

    for i, gold_set in enumerate(gold_acos):
        n_gold = len(gold_set)
        if n_gold == 1:
            groups["single"].append(i)
        elif n_gold >= 2:
            groups["multi"].append(i)

    out: Dict[str, Dict[str, Any]] = {}

    for group_name, idxs in groups.items():
        psets = [pred_acos[i] for i in idxs]
        gsets = [gold_acos[i] for i in idxs]

        metrics = _prf_from_sets(psets, gsets)
        metrics["n_sentences"] = len(idxs)

        if group_name == "multi":
            predicted_ge2 = sum(len(pred_acos[i]) >= 2 for i in idxs)
            metrics["predicted_ge2"] = predicted_ge2
            metrics["multi_record_recovery_rate"] = (
                predicted_ge2 / len(idxs) if idxs else 0.0
            )

        out[group_name] = metrics

    return out


def _cardinality_bucket(n: int) -> str:
    if n <= 3:
        return str(n)
    return "4+"


def _evaluate_cardinality(
    pred_acos: Sequence[set[Quad]],
    gold_acos: Sequence[set[Quad]],
) -> Dict[str, Any]:
    """
    Diagnose multi-instance extraction independently of tuple correctness.
    """
    by_bucket: Dict[str, Dict[str, Any]] = {
        "1": {"n_sentences": 0, "sum_gold": 0, "sum_pred": 0,
              "pred_ge_gold": 0, "exact_cardinality": 0},
        "2": {"n_sentences": 0, "sum_gold": 0, "sum_pred": 0,
              "pred_ge_gold": 0, "exact_cardinality": 0},
        "3": {"n_sentences": 0, "sum_gold": 0, "sum_pred": 0,
              "pred_ge_gold": 0, "exact_cardinality": 0},
        "4+": {"n_sentences": 0, "sum_gold": 0, "sum_pred": 0,
               "pred_ge_gold": 0, "exact_cardinality": 0},
    }

    total_abs_error = 0
    exact = 0

    for p, g in zip(pred_acos, gold_acos):
        ng = len(g)
        np_ = len(p)

        bucket = _cardinality_bucket(ng)
        b = by_bucket[bucket]

        b["n_sentences"] += 1
        b["sum_gold"] += ng
        b["sum_pred"] += np_
        b["pred_ge_gold"] += int(np_ >= ng)
        b["exact_cardinality"] += int(np_ == ng)

        total_abs_error += abs(np_ - ng)
        exact += int(np_ == ng)

    n_sentences = len(gold_acos)

    for b in by_bucket.values():
        n = b["n_sentences"]
        if n:
            b["mean_gold"] = b["sum_gold"] / n
            b["mean_pred"] = b["sum_pred"] / n
            b["pred_ge_gold_rate"] = b["pred_ge_gold"] / n
            b["exact_cardinality_rate"] = b["exact_cardinality"] / n
        else:
            b["mean_gold"] = 0.0
            b["mean_pred"] = 0.0
            b["pred_ge_gold_rate"] = 0.0
            b["exact_cardinality_rate"] = 0.0

        del b["sum_gold"]
        del b["sum_pred"]

    return {
        "n_sentences": n_sentences,
        "mean_absolute_cardinality_error": (
            total_abs_error / n_sentences if n_sentences else 0.0
        ),
        "exact_cardinality_rate": (
            exact / n_sentences if n_sentences else 0.0
        ),
        "by_gold_cardinality": by_bucket,
    }


def evaluate_acos(
    gold: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Run the common ACOS evaluation.

    Primary evaluation:
      - strict exact match on original aspect/opinion strings
      - exact category
      - canonical sentiment
      - per-sentence set semantics

    Secondary control:
      - aspect/opinion lowercase
      - whitespace runs collapsed to one space
      - category and sentiment remain exact/canonical as in the primary metric

    Returns:
      - primary ACOS exact-match metrics
      - cascade AO -> ACO -> ACOS
      - implicit/explicit breakdown
      - single-record vs multi-record breakdown
      - cardinality diagnostics
      - secondary light-normalized string control

    The PRIMARY metric remains strict ACOS exact match on the original strings.
    """
    aligned = _align_records(gold, predictions)

    gold_acos: List[set[Quad]] = []
    pred_acos: List[set[Quad]] = []

    gold_acos_light: List[set[Quad]] = []
    pred_acos_light: List[set[Quad]] = []

    for _, gold_record, pred_record in aligned:
        # Primary: strict original strings.
        gold_acos.append(_quad_set(gold_record))
        pred_acos.append(_quad_set(pred_record))

        # Secondary control: lowercase + whitespace collapse on A/O only.
        gold_acos_light.append(_quad_set_light(gold_record))
        pred_acos_light.append(_quad_set_light(pred_record))

    # ------------------------------------------------------------------
    # PRIMARY strict-string evaluation
    # ------------------------------------------------------------------
    gold_ao = [_project_set(qs, "AO") for qs in gold_acos]
    pred_ao = [_project_set(qs, "AO") for qs in pred_acos]

    gold_aco = [_project_set(qs, "ACO") for qs in gold_acos]
    pred_aco = [_project_set(qs, "ACO") for qs in pred_acos]

    m_ao = _prf_from_sets(pred_ao, gold_ao)
    m_aco = _prf_from_sets(pred_aco, gold_aco)
    m_acos = _prf_from_sets(pred_acos, gold_acos)

    cascade = {
        "AO": {
            **m_ao,
            "delta_f1_from_previous": None,
        },
        "ACO": {
            **m_aco,
            "delta_f1_from_previous": m_aco["f1"] - m_ao["f1"],
        },
        "ACOS": {
            **m_acos,
            "delta_f1_from_previous": m_acos["f1"] - m_aco["f1"],
        },
    }

    # ------------------------------------------------------------------
    # SECONDARY light-normalized control
    # ------------------------------------------------------------------
    gold_ao_light = [_project_set(qs, "AO") for qs in gold_acos_light]
    pred_ao_light = [_project_set(qs, "AO") for qs in pred_acos_light]

    gold_aco_light = [_project_set(qs, "ACO") for qs in gold_acos_light]
    pred_aco_light = [_project_set(qs, "ACO") for qs in pred_acos_light]

    m_ao_light = _prf_from_sets(pred_ao_light, gold_ao_light)
    m_aco_light = _prf_from_sets(pred_aco_light, gold_aco_light)
    m_acos_light = _prf_from_sets(pred_acos_light, gold_acos_light)

    cascade_light = {
        "AO": {
            **m_ao_light,
            "delta_f1_from_previous": None,
        },
        "ACO": {
            **m_aco_light,
            "delta_f1_from_previous": (
                m_aco_light["f1"] - m_ao_light["f1"]
            ),
        },
        "ACOS": {
            **m_acos_light,
            "delta_f1_from_previous": (
                m_acos_light["f1"] - m_aco_light["f1"]
            ),
        },
    }

    secondary = {
        "protocol": "lowercase_whitespace_collapsed_on_aspect_opinion",
        "primary": m_acos_light,
        "cascade": cascade_light,
        "breakdown_implicit_explicit": _evaluate_breakdown(
            pred_acos_light, gold_acos_light
        ),
        "single_vs_multi": _evaluate_single_multi(
            pred_acos_light, gold_acos_light
        ),
    }

    return {
        "protocol": "exact_match_strings",
        "n_sentences": len(aligned),
        "primary": m_acos,
        "cascade": cascade,
        "breakdown_implicit_explicit": _evaluate_breakdown(
            pred_acos, gold_acos
        ),
        "single_vs_multi": _evaluate_single_multi(
            pred_acos, gold_acos
        ),
        "cardinality": _evaluate_cardinality(
            pred_acos, gold_acos
        ),
        "secondary_normalized_strings": secondary,
    }

def print_acos_report(results: Mapping[str, Any], title: str = "ACOS") -> None:
    """Print a compact report similar to the existing ModernBERT evaluator."""
    width = 78

    print("\n" + "=" * width)
    print(f"RISULTATI EXACT MATCH ACOS — {title}")
    print("=" * width)

    m = results["primary"]
    print(f"{'protocollo':<28}{'P':>9}{'R':>9}{'F1':>9}{'pred':>10}{'gold':>10}")
    print("-" * width)
    print(
        f"{'su STRINGHE (primaria)':<28}"
        f"{m['precision']:>9.4f}"
        f"{m['recall']:>9.4f}"
        f"{m['f1']:>9.4f}"
        f"{m['n_pred']:>10}"
        f"{m['n_gold']:>10}"
    )

    if m["n_gold"] and m["n_pred"] > 1.5 * m["n_gold"]:
        print(
            f"\nNOTA: {m['n_pred']} predizioni contro {m['n_gold']} gold "
            "-> possibile sovra-generazione."
        )

    print("\n" + "=" * width)
    print("DECADIMENTO A CASCATA — EXACT MATCH SU STRINGHE")
    print("=" * width)
    print(f"{'stadio':<28}{'P':>9}{'R':>9}{'F1':>9}{'perdita':>11}")
    print("-" * width)

    names = {
        "AO": "(A,O) pairing",
        "ACO": "+ categoria",
        "ACOS": "+ sentiment = quadrupla",
    }

    for level in ("AO", "ACO", "ACOS"):
        x = results["cascade"][level]
        delta = x["delta_f1_from_previous"]
        delta_str = "" if delta is None else f"{delta:+.4f}"

        print(
            f"{names[level]:<28}"
            f"{x['precision']:>9.4f}"
            f"{x['recall']:>9.4f}"
            f"{x['f1']:>9.4f}"
            f"{delta_str:>11}"
        )

    if "secondary_normalized_strings" in results:
        sec = results["secondary_normalized_strings"]
        sm = sec["primary"]

        print("\n" + "=" * width)
        print("CONTROLLO SECONDARIO — A/O LOWERCASE + COLLASSO SPAZI")
        print("=" * width)
        print(
            f"{'protocollo':<28}{'P':>9}{'R':>9}{'F1':>9}"
            f"{'pred':>10}{'gold':>10}"
        )
        print("-" * width)
        print(
            f"{'stringhe normalizzate':<28}"
            f"{sm['precision']:>9.4f}"
            f"{sm['recall']:>9.4f}"
            f"{sm['f1']:>9.4f}"
            f"{sm['n_pred']:>10}"
            f"{sm['n_gold']:>10}"
        )

        print("\nCascata secondaria:")
        print(f"{'stadio':<28}{'P':>9}{'R':>9}{'F1':>9}{'perdita':>11}")
        print("-" * width)

        for level in ("AO", "ACO", "ACOS"):
            x = sec["cascade"][level]
            delta = x["delta_f1_from_previous"]
            delta_str = "" if delta is None else f"{delta:+.4f}"

            print(
                f"{names[level]:<28}"
                f"{x['precision']:>9.4f}"
                f"{x['recall']:>9.4f}"
                f"{x['f1']:>9.4f}"
                f"{delta_str:>11}"
            )

    print("\n" + "=" * width)
    print("BREAKDOWN IMPLICIT / EXPLICIT")
    print("=" * width)
    print(f"{'tipo':<14}{'P':>9}{'R':>9}{'F1':>9}{'pred':>10}{'gold':>10}")
    print("-" * width)

    for t in TYPE_ORDER:
        x = results["breakdown_implicit_explicit"][t]
        print(
            f"{t:<14}"
            f"{x['precision']:>9.4f}"
            f"{x['recall']:>9.4f}"
            f"{x['f1']:>9.4f}"
            f"{x['n_pred']:>10}"
            f"{x['n_gold']:>10}"
        )

    print("\n" + "=" * width)
    print("BREAKDOWN SINGLE-RECORD / MULTI-RECORD")
    print("=" * width)
    print(
        f"{'subset':<14}{'frasi':>9}{'P':>9}{'R':>9}{'F1':>9}"
        f"{'pred':>10}{'gold':>10}"
    )
    print("-" * width)

    for subset in ("single", "multi"):
        x = results["single_vs_multi"][subset]
        print(
            f"{subset:<14}"
            f"{x['n_sentences']:>9}"
            f"{x['precision']:>9.4f}"
            f"{x['recall']:>9.4f}"
            f"{x['f1']:>9.4f}"
            f"{x['n_pred']:>10}"
            f"{x['n_gold']:>10}"
        )

    multi = results["single_vs_multi"]["multi"]
    print(
        "\nMulti-record recovery rate "
        f"(gold >=2, pred >=2): "
        f"{multi.get('predicted_ge2', 0)}/{multi['n_sentences']} "
        f"({100 * multi.get('multi_record_recovery_rate', 0.0):.1f}%)"
    )

    print("\n" + "=" * width)
    print("DIAGNOSTICA CARDINALITÀ")
    print("=" * width)
    print(
        f"{'gold #quad':<12}{'frasi':>9}{'gold medio':>13}"
        f"{'pred medio':>13}{'pred>=gold':>14}{'card esatta':>14}"
    )
    print("-" * width)

    for bucket in ("1", "2", "3", "4+"):
        x = results["cardinality"]["by_gold_cardinality"][bucket]
        print(
            f"{bucket:<12}"
            f"{x['n_sentences']:>9}"
            f"{x['mean_gold']:>13.3f}"
            f"{x['mean_pred']:>13.3f}"
            f"{100*x['pred_ge_gold_rate']:>13.1f}%"
            f"{100*x['exact_cardinality_rate']:>13.1f}%"
        )

    print(
        f"\nMAE cardinalità: "
        f"{results['cardinality']['mean_absolute_cardinality_error']:.4f}"
    )
    print(
        f"Exact-cardinality rate complessivo: "
        f"{100 * results['cardinality']['exact_cardinality_rate']:.1f}%"
    )


def save_evaluation(results: Mapping[str, Any], path: str) -> None:
    """Save an evaluation result dictionary as JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
