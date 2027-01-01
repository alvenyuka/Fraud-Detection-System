"""Tests for the two checks, on a few transfers worked out by hand."""
import pandas as pd
import pytest

from simple_rule import leave_some_behind, two_checks, wider_check

MILLION = 1_000_000


@pytest.fixture
def transfers():
    return pd.DataFrame({
        "amount": [500.0, 499.0, 940.0, 10.0 * MILLION, 10.0 * MILLION, 10.0 * MILLION, 9.6 * MILLION],
        "oldbalanceOrg": [500.0, 500.0, 1000.0, 10.0 * MILLION, 25.0 * MILLION, 3.0 * MILLION, 25.0 * MILLION],
        "newbalanceOrig": [0.0, 1.0, 60.0, 0.0, 15.0 * MILLION, 0.0, 15.4 * MILLION],
        "oldbalanceDest": [100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "newbalanceDest": [600.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    })


def test_two_checks(transfers):
    """Whole balance, or exactly 10 million from an account that has it."""
    assert two_checks(transfers).tolist() == [True, False, False, True, True, False, False]


def test_wider_check(transfers):
    """At least 95% of what the sender could send. The sixth sender does not have 10 million."""
    assert wider_check(transfers).tolist() == [True, True, False, True, True, False, True]


def test_leaving_one_percent_gets_past_the_two_checks(transfers):
    changed = leave_some_behind(transfers, 0.01)
    assert not two_checks(changed).any()
    first = changed.iloc[0]
    assert first["amount"] == pytest.approx(495)
    assert first["newbalanceOrig"] == pytest.approx(5)
    assert first["newbalanceDest"] == pytest.approx(595)


def test_a_recipient_that_was_not_recorded_stays_that_way(transfers):
    changed = leave_some_behind(transfers, 0.01)
    assert changed.iloc[1]["newbalanceDest"] == 0


def test_a_sender_balance_that_never_changed_stays_that_way(transfers):
    transfers["newbalanceOrig"] = transfers["oldbalanceOrg"]
    changed = leave_some_behind(transfers, 0.01)
    assert (changed["newbalanceOrig"] == transfers["oldbalanceOrg"]).all()
