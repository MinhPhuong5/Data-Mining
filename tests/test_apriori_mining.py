"""Unit tests cho module src.apriori_mining với dữ liệu tự tính bằng tay."""

from __future__ import annotations

import pandas as pd
import pytest

from src.apriori_mining import (
    experiment_confidence_thresholds,
    experiment_min_support,
    filter_meaningful_rules,
    find_frequent_itemsets,
    interpret_lift,
    mine_association_rules,
)


def _make_hand_calculated_basket() -> pd.DataFrame:
    """Tạo 5 giao dịch nhỏ để đối chiếu kết quả tính tay:

    T1: {A, B, C}
    T2: {A, B}
    T3: {A, B, D}
    T4: {B, C}
    T5: {C, D}

    Tính tay:
    - Support(A) = 3/5 = 0.6
    - Support(B) = 4/5 = 0.8
    - Support(C) = 3/5 = 0.6
    - Support(D) = 2/5 = 0.4
    - Support(A, B) = 3/5 = 0.6
    - Support(B, C) = 2/5 = 0.4
    - Confidence(A -> B) = Support(A, B) / Support(A) = 0.6 / 0.6 = 1.0
    - Lift(A -> B) = Confidence(A -> B) / Support(B) = 1.0 / 0.8 = 1.25 (> 1: dương)
    - Confidence(C -> B) = 0.4 / 0.6 = 2/3 = 0.666667
    - Lift(C -> B) = (2/3) / 0.8 = 5/6 = 0.833333 (< 1: âm)
    """
    return pd.DataFrame(
        [
            {"A": 1, "B": 1, "C": 1, "D": 0},
            {"A": 1, "B": 1, "C": 0, "D": 0},
            {"A": 1, "B": 1, "C": 0, "D": 1},
            {"A": 0, "B": 1, "C": 1, "D": 0},
            {"A": 0, "B": 0, "C": 1, "D": 1},
        ],
        index=["T1", "T2", "T3", "T4", "T5"],
        dtype="uint8",
    )


def test_find_frequent_itemsets_matches_hand_calculation() -> None:
    basket = _make_hand_calculated_basket()
    itemsets = find_frequent_itemsets(basket, min_support=0.4)

    support_map = {row["itemsets"]: row["support"] for _, row in itemsets.iterrows()}

    assert support_map[frozenset({"B"})] == pytest.approx(0.8)
    assert support_map[frozenset({"A"})] == pytest.approx(0.6)
    assert support_map[frozenset({"C"})] == pytest.approx(0.6)
    assert support_map[frozenset({"D"})] == pytest.approx(0.4)
    assert support_map[frozenset({"A", "B"})] == pytest.approx(0.6)
    assert support_map[frozenset({"B", "C"})] == pytest.approx(0.4)
    # {A, C} chỉ xuất hiện 1/5 = 0.2 < 0.4 nên không được xuất hiện
    assert frozenset({"A", "C"}) not in support_map


def test_association_rules_metrics_match_hand_calculation() -> None:
    basket = _make_hand_calculated_basket()
    itemsets = find_frequent_itemsets(basket, min_support=0.4)
    rules = mine_association_rules(itemsets, metric="confidence", min_threshold=0.5)

    # Kiểm tra luật A -> B
    rule_ab = rules[
        (rules["antecedents"] == frozenset({"A"}))
        & (rules["consequents"] == frozenset({"B"}))
    ]
    assert len(rule_ab) == 1
    assert rule_ab.iloc[0]["support"] == pytest.approx(0.6)
    assert rule_ab.iloc[0]["confidence"] == pytest.approx(1.0)
    assert rule_ab.iloc[0]["lift"] == pytest.approx(1.25)
    assert "dương" in rule_ab.iloc[0]["lift_interpretation"].lower()

    # Kiểm tra luật C -> B (liên kết âm: Lift = 5/6 < 1)
    rule_cb = rules[
        (rules["antecedents"] == frozenset({"C"}))
        & (rules["consequents"] == frozenset({"B"}))
    ]
    assert len(rule_cb) == 1
    assert rule_cb.iloc[0]["support"] == pytest.approx(0.4)
    assert rule_cb.iloc[0]["confidence"] == pytest.approx(2 / 3)
    assert rule_cb.iloc[0]["lift"] == pytest.approx(5 / 6)
    assert "âm" in rule_cb.iloc[0]["lift_interpretation"].lower()


def test_changing_min_support_changes_itemset_count_monotonically() -> None:
    basket = _make_hand_calculated_basket()
    exp = experiment_min_support(basket, support_thresholds=[0.2, 0.4, 0.6, 0.8])

    counts = exp["num_itemsets"].tolist()
    # min_support tăng dần thì số tập phổ biến phải giảm dần (không tăng)
    assert counts == sorted(counts, reverse=True)
    # Ở 0.8 chỉ có duy nhất {B}
    assert exp.loc[exp["min_support"] == 0.8, "num_itemsets"].iat[0] == 1


def test_filter_meaningful_rules_and_confidence_experiment() -> None:
    basket = _make_hand_calculated_basket()
    itemsets = find_frequent_itemsets(basket, min_support=0.4)
    rules = mine_association_rules(itemsets, metric="confidence", min_threshold=0.5)

    filtered = filter_meaningful_rules(
        rules, min_support=0.5, min_confidence=0.7, min_lift=1.1
    )
    # Chỉ còn A -> B và B -> A (đều có support=0.6, lift=1.25, conf >= 0.75)
    assert len(filtered) == 2
    assert (filtered["lift"] >= 1.1).all()

    conf_exp = experiment_confidence_thresholds(itemsets, [0.5, 0.75, 0.95])
    assert conf_exp["num_rules"].tolist() == sorted(conf_exp["num_rules"].tolist(), reverse=True)


def test_interpret_lift_and_invalid_min_support() -> None:
    assert "dương" in interpret_lift(1.5).lower()
    assert "độc lập" in interpret_lift(1.0).lower()
    assert "âm" in interpret_lift(0.8).lower()

    basket = _make_hand_calculated_basket()
    with pytest.raises(ValueError):
        find_frequent_itemsets(basket, min_support=0.0)
    with pytest.raises(ValueError):
        find_frequent_itemsets(basket, min_support=1.5)
