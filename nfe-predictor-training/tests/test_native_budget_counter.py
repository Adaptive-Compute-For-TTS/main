import pytest
from scripts.benchmark_native_budgets import physical_counts


def test_native_budget_counter_accounts_for_every_patch():
    assert physical_counts([0,10,20],30,10)==[10,10,10]
    assert physical_counts([0,4],8,4)==[4,4]


def test_missing_or_extra_model_evaluations_cannot_be_claimed_as_budget():
    for starts,total,budget in [([],0,10),([1,11],21,10),([0,10],21,10),([0,9],19,10)]:
        with pytest.raises(ValueError):physical_counts(starts,total,budget)
