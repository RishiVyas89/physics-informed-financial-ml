"""Causal windows indexed by full-snapshot row and exchange-session ordinal."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, Holiday, GoodFriday,
    USMartinLutherKingJr, USPresidentsDay, USMemorialDay, USLaborDay,
    USThanksgivingDay, nearest_workday, sunday_to_monday)
from mlp import preprocess


class DevelopmentClosures(AbstractHolidayCalendar):
    """NYSE full-day closures for the historical 2011–March 2023 interval."""
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def session_ordinals(dates):
    dates = pd.DatetimeIndex(dates)
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Unordered or duplicate dates")
    if dates.min() < pd.Timestamp("2011-01-01") or dates.max() > pd.Timestamp("2023-03-21"):
        raise ValueError("Outside historical calendar coverage")
    closures = DevelopmentClosures().holidays(dates.min(), dates.max()).union(
        pd.to_datetime(["2012-10-29", "2012-10-30", "2018-12-05"]))
    expected = pd.bdate_range(dates.min(), dates.max()).difference(closures)
    positions = expected.get_indexer(dates)
    if (positions < 0).any():
        raise ValueError("Snapshot includes a date outside the session calendar")
    return positions


def windows(x, sessions, origins, length):
    origins = np.asarray(origins, dtype=int)
    if length < 1 or len(sessions) != len(x) or np.any(np.diff(sessions) <= 0):
        raise ValueError("Invalid chronology or length")
    if np.any((origins < 0) | (origins >= len(x))):
        raise ValueError("Invalid supervised origin")
    indices = origins[:, None] + np.arange(1-length, 1)
    safe = indices.clip(min=0)
    reason = np.full(len(origins), "eligible", dtype=object)
    reason[~np.isfinite(x[safe]).all(axis=(1, 2))] = "nonfinite"
    reason[(np.diff(sessions[safe], axis=1) != 1).any(axis=1)] = "session_gap"
    reason[indices[:, 0] < 0] = "history"
    return indices, reason


def training_preprocessing(x, training_maps, supervised_targets):
    if any(len(m) != len(supervised_targets) or (m < 0).any() for m in training_maps):
        raise ValueError("Incomplete training map")
    if any(not np.array_equal(m[:, -1], training_maps[0][:, -1]) for m in training_maps):
        raise ValueError("Mismatched training origins")
    rows = np.unique(np.concatenate([m.ravel() for m in training_maps]))
    return preprocess(x[rows], supervised_targets)
