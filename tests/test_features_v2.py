"""Survey-code cleaning for the extra questionnaire inputs."""
import numpy as np
import pandas as pd

from experiments.select_features_v2 import GROUPS, REFERENCE, SAME_NAMES, clean_extra


def raw(**changes):
    row = {name: np.nan for name in [*SAME_NAMES, 'ALCDAY', 'AVEDRNK', 'HAVARTH', 'PHYSHLTH', 'MENTHLTH']}
    return pd.DataFrame([{**row, **changes}])


def value(name, **changes):
    return clean_extra(raw(**changes))[name].iloc[0]


def test_alcohol_days_share_one_unit():
    assert value('ALC_DAYS', ALCDAY=107) == 30
    assert value('ALC_DAYS', ALCDAY=230) == 30
    assert value('ALC_DAYS', ALCDAY=888) == 0
    assert np.isnan(value('ALC_DAYS', ALCDAY=777))


def test_nondrinkers_have_zero_drinks_but_unknown_stays_missing():
    for name in ['ALC_AVG', 'BINGE', 'MAX_DRINKS']:
        assert value(name, ALCDAY=888) == 0
        assert np.isnan(value(name, ALCDAY=999))
    assert value('ALC_AVG', ALCDAY=101, AVEDRNK=2) == 2
    assert np.isnan(value('ALC_AVG', ALCDAY=101, AVEDRNK=77))
    assert np.isnan(value('MAX_DRINKS', ALCDAY=101, MAXDRNKS=88))


def test_poor_health_days_skipped_when_no_bad_days():
    assert value('POORHLTH', PHYSHLTH=0, MENTHLTH=0) == 0
    assert np.isnan(value('POORHLTH', PHYSHLTH=5, MENTHLTH=0))


def test_refusals_are_missing_and_reference_groups_are_not_selectable():
    assert np.isnan(value('HAVARTH', HAVARTH=9))
    assert value('CHILDREN', CHILDREN=88) == 0
    selectable = {c for g in GROUPS.values() for c in g}
    assert not selectable & {c for g in REFERENCE.values() for c in g}
