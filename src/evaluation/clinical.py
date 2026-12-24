"""Scoring and geographic uncertainty for already-locked clinical predictions."""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.profile import CLINICAL12


def calibrated_probabilities(calibrator, raw_scores):
    """Match inference, which converts each raw score to float64 before logit."""
    raw = np.asarray(raw_scores, dtype=np.float64)
    transformed = logit(np.clip(raw, 1e-8, 1 - 1e-8)).reshape(-1, 1)
    return calibrator.predict_proba(transformed)[:, 1]


def predictions_for_frame(frame, raw, probability, threshold, prior):
    missing = frame[list(CLINICAL12)].isna().sum(axis=1)
    supported = frame._AGE80.notna() & frame.BMI.notna() & missing.le(2)
    return pd.DataFrame({
        'source_row': frame.source_row,
        'state': frame._STATE,
        'survey_year': frame.survey_year,
        'age': frame._AGE80,
        'label': frame.target,
        'raw_score': raw,
        'probability': probability,
        'constant_probability': prior,
        'threshold': threshold,
        'flagged': raw >= threshold,
        'demo_supported': supported,
        'missing_features': missing,
    })


def sufficient_statistics(rows):
    positive = rows.label.eq(1)
    flagged = rows.flagged.astype(bool)
    return pd.DataFrame({
        'state': rows.get('state', pd.Series(0, index=rows.index)),
        'tp': positive & flagged,
        'fp': ~positive & flagged,
        'fn': positive & ~flagged,
        'tn': ~positive & ~flagged,
        'loss': (rows.probability - rows.label) ** 2,
        'constant_loss': (rows.constant_probability - rows.label) ** 2,
        'rows': 1,
    })


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def assess_group(rows):
    totals = sufficient_statistics(rows).drop(columns='state').sum()
    tp, fp, fn, tn = (int(totals[key]) for key in ['tp', 'fp', 'fn', 'tn'])
    positive = tp + fn
    brier = ratio(totals.loss, len(rows))
    constant = ratio(totals.constant_loss, len(rows))
    two_classes = 0 < positive < len(rows)
    # Calibrated scores are comparable across outer folds with different models.
    return {
        'rows': len(rows), 'positive': positive,
        'recall': ratio(tp, tp + fn), 'precision': ratio(tp, tp + fp),
        'brier': brier, 'constant_brier': constant,
        'brier_delta_vs_constant': brier - constant if brier is not None else None,
        'ap': float(average_precision_score(rows.label, rows.probability)) if two_classes else None,
        'roc_auc': float(roc_auc_score(rows.label, rows.probability)) if two_classes else None,
        'confusion': [[tn, fp], [fn, tp]],
    }


def clustered_intervals(rows, n_boot=1000, seed=2025):
    """Resample entire jurisdictions, with undefined replicates reported."""
    grouped = sufficient_statistics(rows).groupby('state').sum()
    states = len(grouped)
    if states < 2:
        return {'clusters': states, 'replicates': n_boot, 'status': 'insufficient_clusters'}
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(states, np.full(states, 1 / states), size=n_boot)
    values = pd.DataFrame(counts @ grouped.to_numpy(), columns=grouped.columns)
    series = {
        'recall': values.tp / (values.tp + values.fn),
        'precision': values.tp / (values.tp + values.fp),
        'brier': values.loss / values.rows,
        'brier_delta_vs_constant': (values.loss - values.constant_loss) / values.rows,
    }
    report = {'clusters': states, 'replicates': n_boot, 'status': 'estimated',
              'method': 'percentile bootstrap resampling jurisdictions'}
    for name, data in series.items():
        valid = data.dropna().to_numpy()
        report[name] = {'ci95': np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
                        'valid_replicates': len(valid)}
    return report


def summarize_predictions(rows):
    groups = {'all_records': rows, 'demo_supported_records': rows.loc[rows.demo_supported],
              'age18_44': rows.loc[rows.age.between(18, 44)],
              'age45_64': rows.loc[rows.age.between(45, 64)],
              'age65_plus': rows.loc[rows.age.ge(65)],
              'age_unknown': rows.loc[rows.age.isna()]}
    if 'missing_features' in rows:
        for name, mask in [('missing_0', rows.missing_features.eq(0)),
                           ('missing_1_2', rows.missing_features.between(1, 2)),
                           ('missing_3_plus', rows.missing_features.ge(3))]:
            groups[name] = rows.loc[mask]
    results = {name: assess_group(group) for name, group in groups.items()}
    results['demo_coverage'] = float(rows.demo_supported.mean())
    results['ci95'] = {name: clustered_intervals(groups[name])
                       for name in ['all_records', 'demo_supported_records', 'age18_44']}
    observed, predicted = calibration_curve(rows.label, rows.probability, n_bins=10, strategy='quantile')
    results['calibration_curve'] = {'mean_predicted': predicted.tolist(), 'observed': observed.tolist()}
    results['by_state'] = [{'state': int(state), **assess_group(group)}
                           for state, group in rows.groupby('state')]
    results['state_ranges'] = {}
    for metric in ['recall', 'precision', 'brier']:
        values = [item[metric] for item in results['by_state'] if item[metric] is not None]
        results['state_ranges'][metric] = [min(values), max(values)] if values else None
    return results
