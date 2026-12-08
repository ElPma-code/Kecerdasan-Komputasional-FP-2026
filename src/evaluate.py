"""Evaluasi & perbandingan metode (S4): metrik, uji McNemar, CI bootstrap per sesi, results CSV.

Pemilik: Gabby. Dipakai oleh S1, S3, S4, S5; modul/notebook lain hanya import (Roadmap §2, §7.4).
Spesifikasi: Roadmap §9 S4, §10 (metrik), §8 D11 (skema results), D13 (seed 42).
Uji dengan prediksi dummy di tests/test_evaluate.py -> jalankan `pytest tests/` dari root repo.

Pemakaian dari notebook (folder notebooks/):

    import sys; sys.path.append('..')          # root repo
    from src.evaluate import score, confusion, agreement, mcnemar, session_bootstrap_ci, \
        per_session, result_row, save_results

    s = score(df['label_std'], pred)             # dict: accuracy, coverage, *_macro, f1_weighted, per_class
    s['per_class']                               # DataFrame per kelas (urut CL)
    confusion(df['label_std'], pred)             # baris = label, kolom = prediksi (+ NoOutput)
    agreement({'mamdani': p1, 'sugeno': p2, 'tsukamoto': p3})   # % record dengan kelas sama
    mcnemar(df['label_std'], p1, p2)             # p_value; 'exact' jika diskordan < 25
    session_bootstrap_ci(df['label_std'], p1, df['session'])    # (ci_low, ci_high) akurasi

    rows = [result_row(df['label_std'], p, df['session'], scenario='S4', experiment_id='S4-fixed-mamdani',
                       system='fixed_fis', method='mamdani', data='real_qc', owner='Gabby')]
    save_results(rows, 'S4')                     # -> results/results_s4.csv

Prediksi boleh berupa teks (CL / 'NoOutput') atau indeks dari fis_fixed.infer() (0..3, -1 = NoOutput).
Semua metrik berskala 0-1 (bukan persen). NoOutput selalu dihitung salah; coverage dilaporkan terpisah.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CL = ['Very Bad', 'Bad', 'Medium', 'Good']      # urutan kelas baku (sama dengan src/fis_fixed.py)
NO_OUTPUT = 'NoOutput'
SEED = 42                                       # D13
N_BOOT = 1000                                   # §10: 1.000 resample
EXACT_BELOW = 25                                # McNemar: binomial eksak jika diskordan < 25

RESULT_COLS = ['scenario', 'experiment_id', 'system', 'method', 'data', 'n', 'coverage',
               'accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'f1_weighted',
               'ci_low', 'ci_high', 'flip_rate', 'mean_abs_delta_index', 'owner', 'notes']   # D11
SYSTEMS = ('paper_fis', 'fixed_fis', 'crisp')
METHODS = ('mamdani', 'sugeno', 'tsukamoto', '-')
DATA = ('real_qc', 'real_raw', 'grid', 'ideal_box', 'sanity', 'noise')

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / 'results'


# ---------------------------------------------------------------------------------------------
# Label
# ---------------------------------------------------------------------------------------------

def to_labels(y, allow_no_output=True):
    """Ubah label/prediksi ke array teks CL (+ 'NoOutput').

    Menerima teks persis CL atau indeks kelas 0..3 (-1 = NoOutput, seperti output fis_fixed.infer()).
    """
    arr = np.asarray(y, dtype=object).ravel()
    out = np.empty(len(arr), dtype=object)
    for i, v in enumerate(arr):
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            if v == -1:
                out[i] = NO_OUTPUT
            elif 0 <= v < len(CL):
                out[i] = CL[v]
            else:
                raise ValueError(f'indeks kelas tidak dikenal: {v}')
        else:
            out[i] = v
    valid = set(CL) | ({NO_OUTPUT} if allow_no_output else set())
    bad = sorted({str(v) for v in out if v not in valid})
    if bad:
        raise ValueError(f'label tidak dikenal: {bad}. Harus teks persis {CL}'
                         + (f" atau '{NO_OUTPUT}'" if allow_no_output else ''))
    return out


def _pair(y_true, y_pred):
    t = to_labels(y_true, allow_no_output=False)        # label standar tidak pernah NoOutput
    p = to_labels(y_pred)
    if len(t) != len(p):
        raise ValueError(f'panjang y_true ({len(t)}) dan y_pred ({len(p)}) berbeda')
    if len(t) == 0:
        raise ValueError('data kosong')
    return t, p


def classes_present(y_true):
    """Kelas yang benar-benar ada di label, urut CL (data asli: Very Bad dan Bad)."""
    t = set(to_labels(y_true, allow_no_output=False))
    return [c for c in CL if c in t]


# ---------------------------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------------------------

def per_class(y_true, y_pred):
    """Precision, recall, F1 per kelas (urut CL) + support (jumlah label) + predicted (jumlah prediksi).

    Kelas yang tidak ada di label: recall = NaN (tidak terdefinisi). Pembagi 0 lainnya -> 0
    (sama dengan sklearn zero_division=0).
    """
    t, p = _pair(y_true, y_pred)
    rows = []
    for c in CL:
        tp = int(np.sum((t == c) & (p == c)))
        support, predicted = int(np.sum(t == c)), int(np.sum(p == c))
        prec = tp / predicted if predicted else 0.0
        rec = tp / support if support else np.nan
        f1 = (2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0) if support else np.nan
        rows.append({'class': c, 'precision': prec, 'recall': rec, 'f1': f1,
                     'support': support, 'predicted': predicted})
    return pd.DataFrame(rows).set_index('class')


def score(y_true, y_pred):
    """Metrik utama (§10) terhadap label standar.

    Return dict:
      n, coverage (% prediksi bukan NoOutput), accuracy (NoOutput = salah),
      precision_macro, recall_macro, f1_macro  -> rata-rata atas kelas yang ADA di label saja,
      f1_weighted (hanya pembanding angka paper), classes_present, n_no_output, per_class (DataFrame).
    Disebut 'kesesuaian dengan standar', bukan akurasi lapangan.
    """
    t, p = _pair(y_true, y_pred)
    pc = per_class(t, p)
    present = [c for c in CL if pc.loc[c, 'support'] > 0]
    sub = pc.loc[present]
    return {
        'n': len(t),
        'coverage': float(np.mean(p != NO_OUTPUT)),
        'accuracy': float(np.mean(t == p)),
        'precision_macro': float(sub['precision'].mean()),
        'recall_macro': float(sub['recall'].mean()),
        'f1_macro': float(sub['f1'].mean()),
        'f1_weighted': float(np.average(sub['f1'], weights=sub['support'])),
        'classes_present': present,
        'n_no_output': int(np.sum(p == NO_OUTPUT)),
        'per_class': pc,
    }


def confusion(y_true, y_pred, normalize=False):
    """Confusion matrix: baris = label standar (CL), kolom = prediksi (CL + NoOutput).

    normalize=True -> proporsi per baris (baris tanpa data bernilai NaN).
    """
    t, p = _pair(y_true, y_pred)
    cols = CL + [NO_OUTPUT]
    m = pd.DataFrame(0, index=pd.Index(CL, name='label'), columns=pd.Index(cols, name='prediksi'))
    for a, b in zip(t, p):
        m.loc[a, b] += 1
    if normalize:
        m = m.div(m.sum(axis=1).replace(0, np.nan), axis=0)
    return m


def agreement(preds):
    """Matriks kesepakatan antarmetode: proporsi record dengan kelas sama untuk tiap pasangan.

    preds: dict nama -> prediksi (panjang sama). Dua sistem yang sama-sama NoOutput dihitung sepakat.
    """
    names = list(preds)
    P = {k: to_labels(v) for k, v in preds.items()}
    lens = {len(v) for v in P.values()}
    if len(lens) != 1:
        raise ValueError('semua prediksi harus sama panjang')
    m = pd.DataFrame(np.nan, index=names, columns=names)
    for a in names:
        for b in names:
            m.loc[a, b] = float(np.mean(P[a] == P[b]))
    return m


def per_session(y_true, y_pred, session):
    """Hasil per sesi: n, coverage, accuracy (unit independen = sesi, §3.2)."""
    t, p = _pair(y_true, y_pred)
    s = np.asarray(session).ravel()
    if len(s) != len(t):
        raise ValueError('panjang session berbeda dengan y_true')
    df = pd.DataFrame({'session': s, 'correct': t == p, 'covered': p != NO_OUTPUT})
    return (df.groupby('session')
              .agg(n=('correct', 'size'), coverage=('covered', 'mean'), accuracy=('correct', 'mean')))


# ---------------------------------------------------------------------------------------------
# Uji statistik
# ---------------------------------------------------------------------------------------------

def mcnemar(y_true, pred_a, pred_b, exact_below=EXACT_BELOW):
    """Uji McNemar berpasangan: apakah sistem A dan B berbeda kesesuaiannya dengan label?

    b = A benar & B salah, c = A salah & B benar (NoOutput = salah).
    Diskordan (b + c) < exact_below -> binomial eksak dua sisi; selain itu chi-kuadrat dengan
    koreksi kontinuitas. Tidak ada diskordan -> p = 1.
    Return dict: b, c, n_discordant, statistic, p_value, test ('exact' | 'chi2' | 'none').
    """
    t, a = _pair(y_true, pred_a)
    _, bb = _pair(t, pred_b)
    ok_a, ok_b = t == a, t == bb
    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    n = b + c
    if n == 0:
        return {'b': 0, 'c': 0, 'n_discordant': 0, 'statistic': np.nan, 'p_value': 1.0, 'test': 'none'}
    if n < exact_below:
        p = stats.binomtest(b, n, 0.5, alternative='two-sided').pvalue
        return {'b': b, 'c': c, 'n_discordant': n, 'statistic': float(min(b, c)),
                'p_value': float(min(p, 1.0)), 'test': 'exact'}
    chi2 = (abs(b - c) - 1) ** 2 / n
    return {'b': b, 'c': c, 'n_discordant': n, 'statistic': float(chi2),
            'p_value': float(stats.chi2.sf(chi2, df=1)), 'test': 'chi2'}


def mcnemar_table(y_true, preds):
    """McNemar untuk semua pasangan sistem. preds: dict nama -> prediksi. Return DataFrame per pasangan."""
    names = list(preds)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = mcnemar(y_true, preds[a], preds[b])
            rows.append({'A': a, 'B': b, **r})
    return pd.DataFrame(rows)


def session_bootstrap_ci(y_true, y_pred, session, metric='accuracy', n_boot=N_BOOT, seed=SEED,
                         level=0.95, return_samples=False):
    """95% CI block bootstrap per sesi (§10): resample SESI dengan pengembalian, bukan baris.

    metric: nama kunci dari score() (mis. 'accuracy', 'f1_macro') atau fungsi f(y_true, y_pred) -> float.
    Return (ci_low, ci_high), atau (ci_low, ci_high, samples) jika return_samples=True.
    Catatan: data lolos QC hanya 6 sesi, jadi CI akan lebar; laporkan juga per_session().
    """
    t, p = _pair(y_true, y_pred)
    s = np.asarray(session).ravel()
    if len(s) != len(t):
        raise ValueError('panjang session berbeda dengan y_true')
    sessions = pd.unique(s)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(sessions), size=(n_boot, len(sessions)))

    if metric == 'accuracy':        # cepat: cukup jumlah benar dan jumlah record per sesi
        correct = np.array([np.sum((t == p)[s == k]) for k in sessions], float)
        count = np.array([np.sum(s == k) for k in sessions], float)
        samples = correct[draw].sum(1) / count[draw].sum(1)
    else:
        fn = metric if callable(metric) else (lambda yt, yp: score(yt, yp)[metric])
        idx = [np.flatnonzero(s == k) for k in sessions]
        samples = np.empty(n_boot)
        for i, row in enumerate(draw):
            rows = np.concatenate([idx[j] for j in row])
            samples[i] = fn(t[rows], p[rows])

    q = (1 - level) / 2 * 100
    low, high = np.nanpercentile(samples, [q, 100 - q])
    return (float(low), float(high), samples) if return_samples else (float(low), float(high))


# ---------------------------------------------------------------------------------------------
# results/results_s{n}.csv (D11)
# ---------------------------------------------------------------------------------------------

def result_row(y_true, y_pred, session=None, *, scenario, experiment_id, system, method, data, owner,
               notes='', flip_rate=np.nan, mean_abs_delta_index=np.nan, ci=True):
    """Satu baris results sesuai RESULT_COLS. CI dihitung jika session diberikan dan ci=True.

    Kelas yang dipakai untuk macro otomatis ditulis di notes (D11).
    """
    if system not in SYSTEMS:
        raise ValueError(f'system harus salah satu dari {SYSTEMS}, bukan {system!r}')
    if method not in METHODS:
        raise ValueError(f'method harus salah satu dari {METHODS}, bukan {method!r}')
    if data not in DATA:
        raise ValueError(f'data harus salah satu dari {DATA}, bukan {data!r}')
    s = score(y_true, y_pred)
    low = high = np.nan
    if ci and session is not None:
        low, high = session_bootstrap_ci(y_true, y_pred, session)
    macro_note = 'macro atas: ' + ', '.join(s['classes_present'])
    return {
        'scenario': scenario, 'experiment_id': experiment_id, 'system': system, 'method': method,
        'data': data, 'n': s['n'], 'coverage': s['coverage'], 'accuracy': s['accuracy'],
        'precision_macro': s['precision_macro'], 'recall_macro': s['recall_macro'],
        'f1_macro': s['f1_macro'], 'f1_weighted': s['f1_weighted'],
        'ci_low': low, 'ci_high': high,
        'flip_rate': flip_rate, 'mean_abs_delta_index': mean_abs_delta_index,
        'owner': owner, 'notes': f'{macro_note}; {notes}' if notes else macro_note,
    }


def save_results(rows, scenario, path=None):
    """Tulis results/results_s{n}.csv (ditimpa) dengan kolom persis RESULT_COLS.

    rows: list of dict (mis. dari result_row()) atau DataFrame. scenario: 'S1' ... 'S5'.
    Kolom yang tidak dikenal atau experiment_id ganda -> error. Return DataFrame yang ditulis.
    """
    if scenario not in {f'S{i}' for i in range(1, 6)}:
        raise ValueError(f"scenario harus 'S1' ... 'S5', bukan {scenario!r}")
    df = pd.DataFrame(rows)
    extra = [c for c in df.columns if c not in RESULT_COLS]
    if extra:
        raise ValueError(f'kolom tidak dikenal (cek ejaan, D11): {extra}')
    for c in ('scenario', 'experiment_id'):
        if c not in df.columns or df[c].isna().any():
            raise ValueError(f'kolom {c!r} wajib diisi')
    if (df['scenario'] != scenario).any():
        raise ValueError(f'semua baris harus scenario {scenario!r}')
    dup = df['experiment_id'][df['experiment_id'].duplicated()].tolist()
    if dup:
        raise ValueError(f'experiment_id ganda: {dup}')
    df = df.reindex(columns=RESULT_COLS)
    path = Path(path) if path is not None else RESULTS_DIR / f'results_{scenario.lower()}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
