"""Uji unit src/evaluate.py dengan prediksi dummy (Roadmap §9 S4 langkah 1). Jalankan: pytest tests/

Dummy dibuat mirip data lolos QC: 287 record, 6 sesi, label hanya Very Bad / Bad, sebagian NoOutput.
Angka dibandingkan dengan sklearn/scipy dan dengan hitungan tangan.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import evaluate as E  # noqa: E402
from src.evaluate import CL, NO_OUTPUT, RESULT_COLS  # noqa: E402


def dummy(seed=42):
    """287 record, 6 sesi, label VB/Bad, prediksi = label dengan ~10% salah dan ~3% NoOutput."""
    rng = np.random.default_rng(seed)
    session = np.repeat(np.arange(6), [60, 50, 45, 52, 40, 40])
    y = rng.choice(['Very Bad', 'Bad'], size=287, p=[0.523, 0.477])
    pred = y.astype(object).copy()
    flip = rng.random(287) < 0.10
    pred[flip] = np.where(y[flip] == 'Very Bad', 'Bad', 'Medium')
    pred[rng.random(287) < 0.03] = NO_OUTPUT
    return y, pred, session


# ----------------------------------------------------------------------------- label

def test_to_labels_accepts_infer_indices():
    assert list(E.to_labels([0, 1, 2, 3, -1])) == CL + [NO_OUTPUT]
    assert list(E.to_labels(np.array([3, -1]))) == ['Good', NO_OUTPUT]


def test_to_labels_rejects_unknown():
    with pytest.raises(ValueError):
        E.to_labels(['very bad'])                    # huruf kecil -> harus teks persis CL
    with pytest.raises(ValueError):
        E.to_labels([NO_OUTPUT], allow_no_output=False)


# ----------------------------------------------------------------------------- score

def test_score_hand_example():
    y = ['Very Bad'] * 4 + ['Bad'] * 4
    p = ['Very Bad', 'Very Bad', 'Very Bad', 'Bad', 'Bad', 'Bad', 'Medium', NO_OUTPUT]
    s = E.score(y, p)
    assert s['n'] == 8 and s['accuracy'] == 5 / 8 and s['coverage'] == 7 / 8 and s['n_no_output'] == 1
    assert s['classes_present'] == ['Very Bad', 'Bad']
    # VB: P = 3/3, R = 3/4 ; Bad: P = 2/3, R = 2/4
    pc = s['per_class']
    assert pc.loc['Very Bad', 'precision'] == 1 and pc.loc['Very Bad', 'recall'] == 0.75
    assert pc.loc['Bad', 'precision'] == pytest.approx(2 / 3) and pc.loc['Bad', 'recall'] == 0.5
    assert s['precision_macro'] == pytest.approx((1 + 2 / 3) / 2)
    assert s['recall_macro'] == pytest.approx(0.625)
    assert np.isnan(pc.loc['Good', 'recall'])       # kelas tidak ada di label
    assert pc.loc['Medium', 'predicted'] == 1 and pc.loc['Medium', 'precision'] == 0


def test_score_matches_sklearn():
    y, p, _ = dummy()
    s = E.score(y, p)
    labels = ['Very Bad', 'Bad']                     # macro hanya atas kelas yang ada di label
    for avg in ('macro', 'weighted'):
        pr, rc, f1, _ = precision_recall_fscore_support(y, p.astype(str), labels=labels,
                                                        average=avg, zero_division=0)
        if avg == 'macro':
            assert s['precision_macro'] == pytest.approx(pr)
            assert s['recall_macro'] == pytest.approx(rc)
            assert s['f1_macro'] == pytest.approx(f1)
        else:
            assert s['f1_weighted'] == pytest.approx(f1)
    assert s['accuracy'] == pytest.approx(accuracy_score(y, p.astype(str)))


def test_no_output_is_wrong():
    s = E.score(['Bad', 'Bad'], [NO_OUTPUT, NO_OUTPUT])
    assert s['accuracy'] == 0 and s['coverage'] == 0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        E.score(['Bad'], ['Bad', 'Bad'])


# ----------------------------------------------------------------------------- confusion / agreement / per sesi

def test_confusion_counts():
    y, p, _ = dummy()
    m = E.confusion(y, p)
    assert list(m.index) == CL and list(m.columns) == CL + [NO_OUTPUT]
    assert m.to_numpy().sum() == 287
    assert np.trace(m.loc[CL, CL].to_numpy()) == np.sum(y == p)
    assert m[NO_OUTPUT].sum() == np.sum(p == NO_OUTPUT)
    rows = E.confusion(y, p, normalize=True).loc[['Very Bad', 'Bad']].sum(axis=1)
    assert np.allclose(rows, 1)


def test_agreement_matrix():
    a = ['Bad', 'Bad', 'Very Bad', NO_OUTPUT]
    b = ['Bad', 'Very Bad', 'Very Bad', NO_OUTPUT]
    m = E.agreement({'A': a, 'B': b})
    assert m.loc['A', 'A'] == 1 and m.loc['A', 'B'] == 0.75 and m.loc['B', 'A'] == 0.75


def test_per_session():
    y, p, s = dummy()
    t = E.per_session(y, p, s)
    assert len(t) == 6 and t['n'].sum() == 287
    assert np.average(t['accuracy'], weights=t['n']) == pytest.approx(E.score(y, p)['accuracy'])


# ----------------------------------------------------------------------------- McNemar

def test_mcnemar_exact():
    # b = 1 (A benar, B salah), c = 6 -> p = 2 * P(X <= 1 | n=7, 0,5) = 2 * 8/128 = 0,125
    y = ['Bad'] * 10
    a = ['Bad'] * 1 + ['Very Bad'] * 6 + ['Bad'] * 3
    b = ['Very Bad'] * 1 + ['Bad'] * 6 + ['Bad'] * 3
    r = E.mcnemar(y, a, b)
    assert (r['b'], r['c'], r['test']) == (1, 6, 'exact')
    assert r['p_value'] == pytest.approx(0.125)


def test_mcnemar_chi2():
    # b = 30, c = 10 -> chi2 = (|30-10| - 1)^2 / 40 = 9,025
    y = ['Bad'] * 40
    a = ['Bad'] * 30 + ['Very Bad'] * 10
    b = ['Very Bad'] * 30 + ['Bad'] * 10
    r = E.mcnemar(y, a, b)
    assert r['test'] == 'chi2' and r['statistic'] == pytest.approx(9.025)
    assert r['p_value'] == pytest.approx(0.002663, abs=1e-5)


def test_mcnemar_identical():
    y, p, _ = dummy()
    r = E.mcnemar(y, p, p)
    assert r['p_value'] == 1 and r['test'] == 'none'


def test_mcnemar_table_pairs():
    y, p, _ = dummy()
    t = E.mcnemar_table(y, {'a': p, 'b': p, 'c': y})
    assert len(t) == 3 and set(zip(t['A'], t['B'])) == {('a', 'b'), ('a', 'c'), ('b', 'c')}


# ----------------------------------------------------------------------------- bootstrap

def test_bootstrap_perfect_prediction():
    y, _, s = dummy()
    assert E.session_bootstrap_ci(y, y, s) == (1.0, 1.0)


def test_bootstrap_reproducible_and_contains_point():
    y, p, s = dummy()
    ci1 = E.session_bootstrap_ci(y, p, s)
    ci2 = E.session_bootstrap_ci(y, p, s)
    assert ci1 == ci2                                # seed 42 -> hasil sama
    acc = E.score(y, p)['accuracy']
    assert ci1[0] <= acc <= ci1[1]
    low, high, samples = E.session_bootstrap_ci(y, p, s, return_samples=True)
    assert len(samples) == 1000


def test_bootstrap_resamples_sessions_not_rows():
    # sesi 0 semua benar, sesi 1 semua salah -> akurasi tiap resample hanya bisa dari kombinasi sesi
    y = np.array(['Bad'] * 20)
    p = np.array(['Bad'] * 10 + ['Very Bad'] * 10, dtype=object)
    s = np.repeat([0, 1], 10)
    _, _, samples = E.session_bootstrap_ci(y, p, s, return_samples=True)
    assert set(np.round(samples, 6)) <= {0.0, 0.5, 1.0}


def test_bootstrap_other_metric_matches_accuracy_path():
    y, p, s = dummy()
    fast = E.session_bootstrap_ci(y, p, s)
    slow = E.session_bootstrap_ci(y, p, s, metric=lambda a, b: float(np.mean(a == b)))
    assert fast == pytest.approx(slow)
    lo, hi = E.session_bootstrap_ci(y, p, s, metric='f1_macro', n_boot=200)
    assert 0 <= lo <= hi <= 1


# ----------------------------------------------------------------------------- results CSV

def test_result_row_and_save(tmp_path):
    y, p, s = dummy()
    rows = [E.result_row(y, p, s, scenario='S4', experiment_id=f'S4-dummy-{m}', system='fixed_fis',
                         method=m, data='real_qc', owner='Gabby', notes='dummy')
            for m in ('mamdani', 'sugeno', 'tsukamoto')]
    rows.append(E.result_row(y, y, s, scenario='S4', experiment_id='S4-crisp', system='crisp',
                             method='-', data='real_qc', owner='Gabby'))
    out = tmp_path / 'results_s4.csv'
    E.save_results(rows, 'S4', path=out)
    df = pd.read_csv(out)
    assert list(df.columns) == RESULT_COLS and len(df) == 4
    assert df.loc[3, 'accuracy'] == 1.0
    assert df.loc[0, 'notes'] == 'macro atas: Very Bad, Bad; dummy'
    assert df.loc[0, 'ci_low'] <= df.loc[0, 'accuracy'] <= df.loc[0, 'ci_high']


def test_save_results_rejects_bad_rows(tmp_path):
    out = tmp_path / 'r.csv'
    with pytest.raises(ValueError):                  # salah ketik nama kolom
        E.save_results([{'scenario': 'S4', 'experiment_id': 'x', 'acuracy': 1}], 'S4', path=out)
    with pytest.raises(ValueError):                  # experiment_id ganda
        E.save_results([{'scenario': 'S4', 'experiment_id': 'x'}] * 2, 'S4', path=out)
    with pytest.raises(ValueError):                  # scenario tidak cocok
        E.save_results([{'scenario': 'S3', 'experiment_id': 'x'}], 'S4', path=out)


def test_result_row_validates_values():
    with pytest.raises(ValueError):
        E.result_row(['Bad'], ['Bad'], scenario='S4', experiment_id='x', system='fixed',
                     method='mamdani', data='real_qc', owner='Gabby')


# ----------------------------------------------------------------------------- integrasi dengan fis_fixed

def test_accepts_fis_fixed_output():
    F = pytest.importorskip('src.fis_fixed')
    X = np.array([[5.2, 7.45, 29, 20], [6.0, 8.0, 30, 25], [6.0, 6.5, 30, 25], [6.0, 8.0, 30, np.nan]])
    _, cls, _ = F.infer(X, 'mamdani')
    s = E.score(['Medium', 'Good', 'Very Bad', 'Very Bad'], cls)
    assert s['accuracy'] == 0.75 and s['coverage'] == 0.75      # baris salinitas NaN -> NoOutput
