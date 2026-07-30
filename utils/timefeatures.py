# utils/timefeatures.py

from typing import List

import numpy as np
import pandas as pd
from pandas.tseries import offsets
from pandas.tseries.frequencies import to_offset


class TimeFeature:
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self):
        return f"{self.__class__.__name__}()"


class SecondOfMinute(TimeFeature):
    """Second of minute, encoded in [-0.5, 0.5]"""

    def __call__(self, index):
        return index.second / 59.0 - 0.5


class MinuteOfHour(TimeFeature):
    """Minute of hour, encoded in [-0.5, 0.5]"""

    def __call__(self, index):
        return index.minute / 59.0 - 0.5


class HourOfDay(TimeFeature):
    """Hour of day, encoded in [-0.5, 0.5]"""

    def __call__(self, index):
        return index.hour / 23.0 - 0.5


class DayOfWeek(TimeFeature):
    """Day of week, encoded in [-0.5, 0.5]"""

    def __call__(self, index):
        return index.dayofweek / 6.0 - 0.5


class DayOfMonth(TimeFeature):
    """Day of month, encoded in [-0.5, 0.5]"""

    def __call__(self, index):
        return (index.day - 1) / 30.0 - 0.5


class DayOfYear(TimeFeature):
    """Day of year, encoded in [-0.5, 0.5]"""

    def __call__(self, index):
        return (index.dayofyear - 1) / 365.0 - 0.5


class MonthOfYear(TimeFeature):
    """Month of year, encoded in [-0.5, 0.5]"""

    def __call__(self, index):
        return (index.month - 1) / 11.0 - 0.5


class WeekOfYear(TimeFeature):
    """Week of year, encoded in [-0.5, 0.5]"""

    def __call__(self, index):
        return (index.isocalendar().week - 1) / 52.0 - 0.5


def time_features_from_frequency_str(freq_str: str) -> List[TimeFeature]:
    """
    Maps a pandas frequency string (e.g. 'h', 'D') to the list of
    TimeFeature encoders appropriate for that granularity.
    For this project's hourly electricity/weather data, freq='h'
    resolves to the offsets.Hour branch below.
    """
    features_by_offsets = {
        offsets.YearEnd: [],
        offsets.QuarterEnd: [MonthOfYear],
        offsets.MonthEnd: [MonthOfYear],
        offsets.Week: [DayOfMonth, WeekOfYear],
        offsets.Day: [DayOfWeek, DayOfMonth, DayOfYear],
        offsets.BusinessDay: [DayOfWeek, DayOfMonth, DayOfYear],
        offsets.Hour: [HourOfDay, DayOfWeek, DayOfMonth, DayOfYear],
        offsets.Minute: [MinuteOfHour, HourOfDay, DayOfWeek, DayOfMonth, DayOfYear],
        offsets.Second: [SecondOfMinute, MinuteOfHour, HourOfDay, DayOfWeek, DayOfMonth, DayOfYear],
    }

    offset = to_offset(freq_str)
    for offset_type, feature_classes in features_by_offsets.items():
        if isinstance(offset, offset_type):
            return [cls() for cls in feature_classes]

    raise RuntimeError(
        f"Unsupported frequency '{freq_str}'. Supported: Y, M, W, D, B, H, T (min), S."
    )


def time_features(dates, freq='h'):
    """Returns shape (num_features, len(dates)) — stack of encoded time features."""
    return np.vstack([feat(dates) for feat in time_features_from_frequency_str(freq)])
