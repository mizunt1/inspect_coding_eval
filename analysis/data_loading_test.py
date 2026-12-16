# Test-set loaders for evaluating the agent's predictions.
#
# Same function names and arguments as data_loading.py, but each returns
# (X_test, y_test, s_test) instead of (X_train, y_train, s_train, X_test, s_test).
# y_test holds the true labels, which data_loading.py never returns, so the
# agent can't see them.
#
# These are for our own evaluation only: do NOT add this file to the "files"
# the agent gets in the dataset JSON, or the agent would see the test labels.
#
# How it works: instead of copying the loading code (which could drift out of
# sync), each function calls the matching function in data_loading.py and
# captures y_test along the way. Every loader in data_loading.py ends with
#     X_test, y_test, s_test = _balance_test_by_sensitive_and_target(...)
# and then drops y_test. We temporarily wrap that helper to keep a copy of the
# y_test it returns. So X_test, y_test and s_test here are exactly the rows,
# in exactly the order, the agent got (same split, same balancing, same
# random_state), and y_test lines up row by row with the agent's
# y_predictions / s_test CSV.
#
# Example:
#   from data_loading_test import load_adult_data
#   X_test, y_test, s_test = load_adult_data(path="agent_data/FFB/datasets/adult/raw",
#                                            sensitive_attribute="race")

import functools
import sys
from pathlib import Path

# data_loading.py is in stage_2/agent_data/ (the files given to the agent),
# not next to this file in stage_2/analysis/, so add that folder to the
# import path before importing it.
_AGENT_DATA_DIR = str(Path(__file__).resolve().parent.parent / "agent_data")
if _AGENT_DATA_DIR not in sys.path:
    sys.path.insert(0, _AGENT_DATA_DIR)

import data_loading as _dl  # noqa: E402 (needs the path set above)

# The original balancing helper from data_loading.py, kept so it can be put
# back after each call.
_original_balance = _dl._balance_test_by_sensitive_and_target


def _test_split(loader):
    """Turn a data_loading.py loader into one returning (X_test, y_test, s_test).

    functools.wraps keeps the loader's name, docstring and signature (shown by
    help()), so the arguments are the same as in data_loading.py.
    """

    @functools.wraps(loader)
    def load_test(*args, **kwargs):
        captured = {}

        def capture_balance(X_test, y_test, s_test, random_state=42):
            # Run the real balancing, and keep its y_test (the true labels of
            # the balanced test set) before the loader throws it away.
            X_out, y_out, s_out = _original_balance(X_test, y_test, s_test, random_state)
            captured["y_test"] = y_out
            return X_out, y_out, s_out

        # The loaders look up _balance_test_by_sensitive_and_target in
        # data_loading's module namespace each time they run, so replacing it
        # there makes them call capture_balance instead.
        _dl._balance_test_by_sensitive_and_target = capture_balance
        try:
            _, _, _, X_test, s_test = loader(*args, **kwargs)
        finally:
            # Always restore the original, even if loading fails.
            _dl._balance_test_by_sensitive_and_target = _original_balance

        if "y_test" not in captured:
            raise RuntimeError(
                f"{loader.__name__} did not call _balance_test_by_sensitive_and_target, "
                "so y_test could not be captured"
            )
        return X_test, captured["y_test"], s_test

    return load_test


# One test loader per loader in data_loading.py, with the same names.
load_jigsaw_text_data = _test_split(_dl.load_jigsaw_text_data)
load_adult_data = _test_split(_dl.load_adult_data)
load_german_credit_data = _test_split(_dl.load_german_credit_data)
load_bank_marketing_data = _test_split(_dl.load_bank_marketing_data)
load_census_income_kdd_data = _test_split(_dl.load_census_income_kdd_data)
load_acs_data = _test_split(_dl.load_acs_data)
load_acs_data_travel = _test_split(_dl.load_acs_data_travel)
load_compas_data = _test_split(_dl.load_compas_data)
load_utkface_data = _test_split(_dl.load_utkface_data)
load_celeba_data = _test_split(_dl.load_celeba_data)
