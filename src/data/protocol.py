"""Geographic development folds and an operating threshold learned on train."""
import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupKFold


def geographic_folds(frame, n_splits=3, evaluation_year=2025):
    current = np.flatnonzero(frame.survey_year.to_numpy() == evaluation_year)
    if not len(current):
        raise ValueError("evaluation year has no records")
    groups = frame._STATE.to_numpy()
    for _, local_hold in GroupKFold(n_splits).split(current, groups=groups[current]):
        hold = current[local_hold]
        hold_states = np.unique(groups[hold])
        fit = np.flatnonzero(~np.isin(groups, hold_states))
        if not len(fit):
            raise ValueError("empty training fold")
        yield fit, hold


def select_threshold(y, scores, min_recall=.8):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if y.ndim != 1 or scores.shape != y.shape or not len(y):
        raise ValueError("labels and scores must be matching nonempty vectors")
    if set(np.unique(y)) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("finite scores and both binary classes are required")
    if not 0 < min_recall <= 1:
        raise ValueError("invalid recall target")
    precision, recall, thresholds = precision_recall_curve(y, scores)
    valid = np.flatnonzero(recall[:-1] >= min_recall)
    best = max(valid, key=lambda i: (precision[i], recall[i], thresholds[i]))
    return float(thresholds[best])
