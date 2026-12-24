"""Cleaning and split rules of the rebuilt BRFSS dataset."""
import numpy as np
import pandas as pd

from experiments.build_dataset_v3 import CODED, YEARS, assign_split, clean, raw_names

LEAKY = {'DIABETE4', 'DIABAGE3', 'DIABAGE4', 'DIABTYPE', 'INSULIN1', 'CHKHEMO3', 'EYEEXAM1', 'DIABEYE', 'DIABEYE1',
         'DIABEDU', 'DIABEDU1', 'FEETSORE', 'FEETCHK', 'FEETCHK3', 'BLDSUGAR', 'DOCTDIAB', 'PREDIAB1', 'PREDIAB2',
         'PDIABTST', 'PDIABTS1', 'CHOLMED3', 'PNEUVAC4', 'FLUSHOT7', 'PERSDOC3', 'CHOLCHK3', 'BPMEDS', 'BPMEDS1'}


def one(**answers):
    row = {name: np.nan for name in raw_names(2025).values()}
    return clean(pd.DataFrame([{**row, **answers}])).iloc[0]


def test_unknown_and_refused_answers_are_missing():
    for name in CODED:
        for code in (77, 99, 9):
            if code not in CODED[name][1]:
                assert np.isnan(one(**{name: code})[name]), (name, code)
    assert np.isnan(one(MENTHLTH=77).MENTHLTH) and np.isnan(one(MENTHLTH=99).MENTHLTH)
    assert one(CHECKUP1=8).CHECKUP1 == 8  # never had a checkup is a real answer


def test_none_codes_are_zero_and_units_are_converted():
    assert one(MENTHLTH=88).MENTHLTH == 0
    assert one(CHILDREN=88).CHILDREN == 0
    assert one(_BMI5=2849).BMI == 28.49
    assert one(ALCDAY=107).ALC_DAYS == 30 and one(ALCDAY=215).ALC_DAYS == 15
    assert one(ALCDAY=888).ALC_DAYS == 0 and np.isnan(one(ALCDAY=777).ALC_DAYS)


def test_no_leaky_question_is_read():
    for year in YEARS:
        assert not LEAKY & set(raw_names(year))


def test_split_is_disjoint_stratified_and_repeatable():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({'survey_year': rng.choice(YEARS, 60000), 'state': rng.integers(1, 6, 60000),
                          'target': (rng.random(60000) < .14).astype(int)})
    split = assign_split(frame)
    assert split.notna().all() and split.equals(assign_split(frame))
    share = pd.crosstab([frame.survey_year, frame.state, frame.target], split, normalize='index')
    assert (share.train - .70).abs().max() < .01 and (share.test - .15).abs().max() < .01
    small = pd.DataFrame({'survey_year': 2025, 'state': range(3000), 'target': 1})
    assert abs(assign_split(small).eq('train').mean() - .70) < .03
