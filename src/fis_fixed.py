"""FIS diperbaiki (S3): Mamdani, Sugeno, Tsukamoto yang diturunkan dari ambang standar D3.

Pemilik: Elyne. Modul/notebook lain hanya import, jangan menyalin fungsi (Roadmap §2, §7.4).
Spesifikasi: Roadmap §6 (6 langkah FIS), §7.3 (template), §8 D3-D7.
Angka acuan (§9 S3) diuji di tests/test_fis_fixed.py -> jalankan `pytest tests/` dari root repo.

Pemakaian dari notebook (folder notebooks/):

    import sys; sys.path.append('..')          # root repo
    from src.fis_fixed import CL, FEAT, infer, class_argmax, class_names, assess, to_json, from_json

    X = df[FEAT].to_numpy(float)                 # urutan kolom WAJIB do, ph, temp, sal
    index, cls, alpha = infer(X, 'mamdani')      # cls: 0..3 (urut CL), -1 = NoOutput
    pred = class_names(cls)                      # teks: 'Very Bad' ... 'Good' / 'NoOutput'
    top = class_argmax(alpha)                    # kelas dengan aturan terkuat (D7, untuk S5)
    index, cls, alpha = infer(X, 'sugeno', mult=0.5)   # sweep lebar transisi (S5)

`alpha` berukuran (n, 256): untuk lebih dari ~50.000 baris (mis. grid D10), panggil per potongan.
"""
import json
from pathlib import Path

import numpy as np

CL = ['Very Bad', 'Bad', 'Medium', 'Good']      # urutan kelas baku (indeks 0..3)
VB, B, M, G = range(4)
FEAT = ['do', 'ph', 'temp', 'sal']              # urutan fitur baku
NO_OUTPUT = 'NoOutput'
METHODS = ('mamdani', 'sugeno', 'tsukamoto')
MULT = 3.0                                      # lebar transisi = MULT x akurasi sensor (D4)
FORMAT = 'fis-json/1'

# D3: ambang (urut naik) dan kelas tiap wilayah di antara ambang
D3 = {
    'do':   ([2.5, 4.0, 5.0],                [VB, B, M, G]),
    'ph':   ([7.0, 7.2, 7.5, 8.5, 8.8, 9.5], [VB, B, M, G, M, B, VB]),
    'temp': ([24, 26, 28, 32, 33, 35],       [VB, B, M, G, M, B, VB]),
    'sal':  ([5, 10, 15, 30, 35, 40],        [VB, B, M, G, M, B, VB]),
}
ACC = {'do': 0.3, 'ph': 0.1, 'temp': 0.5, 'sal': 1.0}   # akurasi sensor (DO & salinitas: asumsi)


def widths(var, mult=MULT):
    """D4: lebar transisi = min(mult x akurasi, jarak ke ambang kiri, jarak ke ambang kanan)."""
    gaps = np.diff(D3[var][0])
    return np.minimum(mult * ACC[var], np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf]))


def _fuzzify(t, regions, w, x):
    """Langkah 1 untuk satu variabel. x: (n,) -> mu: (n, 4). Tiap baris berjumlah 1 (Ruspini)."""
    x = np.atleast_1d(np.asarray(x, float))
    good = regions.index(G)
    cols = []
    for k, (tk, wk) in enumerate(zip(t, w)):
        if wk > 0:   # up = derajat x 'sudah melewati' ambang k: 0 di t-w/2, 0,5 di t, 1 di t+w/2
            cols.append(np.clip((x - (tk - wk / 2)) / wk, 0, 1))
        else:        # lebar 0 = crisp. Ambang sisi atas ikut wilayah di bawahnya, sesuai D3 (pH 8,5 = Good)
            cols.append((x > tk if k >= good else x >= tk).astype(float))
    up = np.c_[np.ones(len(x)), np.stack(cols, 1), np.zeros(len(x))]
    mu_region = up[:, :-1] - up[:, 1:]                   # wilayah j terletak di antara ambang j-1 dan j
    mu = np.zeros((len(x), 4))
    for j, c in enumerate(regions):                      # sisi rendah + sisi tinggi digabung jadi 1 label
        mu[:, c] += mu_region[:, j]
    return mu


def fuzzify(var, x, mult=MULT):
    """Langkah 1. x: (n,) -> mu: (n, 4) untuk Very Bad, Bad, Medium, Good."""
    t, regions = D3[var]
    return _fuzzify(np.asarray(t, float), list(regions), widths(var, mult), x)


# D5: rule base lengkap 4^4 = 256 aturan, konsekuen = kelas terburuk dari anteseden (worst-case)
RULES = np.array([(a, b, c, d, min(a, b, c, d))
                  for a in range(4) for b in range(4) for c in range(4) for d in range(4)])


def trap(z, a, b, c, d):
    left = (z - a) / (b - a) if b > a else np.ones_like(z)
    right = (d - z) / (d - c) if d > c else np.ones_like(z)
    return np.clip(np.minimum(left, right), 0, 1)


# D6: sisi output (sama untuk FIS paper dan FIS diperbaiki)
UNIVERSE = (0.0, 100.0, 0.5)                                          # semesta output: awal, akhir, langkah
MAMDANI_SETS = np.array([[0, 0, 20, 30], [20, 30, 45, 55],            # himpunan output Mamdani (trapesium)
                         [45, 55, 70, 80], [70, 80, 100, 100]], float)
SUGENO_Z = np.array([12.5, 37.5, 62.5, 87.5])                         # konstanta Sugeno orde nol
TSUKAMOTO = np.array([[25, -12.5], [50, -12.5],                       # z = a + b * alpha per kelas
                      [50, 12.5], [75, 12.5]])
CUTS = np.array([25.0, 50.0, 75.0])                                   # D7: cut point indeks -> kelas
Z = np.arange(UNIVERSE[0], UNIVERSE[1] + UNIVERSE[2], UNIVERSE[2])
OUT_SETS = np.stack([trap(Z, *p) for p in MAMDANI_SETS])


def tsukamoto_z(cls, alpha):
    """z = mu^-1(alpha). alpha = 1 -> titik tengah kelas; VB & Bad turun, Medium & Good naik."""
    return TSUKAMOTO[cls, 0] + TSUKAMOTO[cls, 1] * alpha


# ---------------------------------------------------------------------------------------------
# Model = semua parameter FIS dalam satu dict. build_model() = FIS baku; from_json() = FIS dari file.
# infer() selalu berjalan lewat model, jadi model yang dimuat ulang memberi angka yang persis sama.
# ---------------------------------------------------------------------------------------------

def _finish(m):
    lo, hi, step = m['universe']
    m['Z'] = np.arange(lo, hi + step, step)
    m['out_sets'] = np.stack([trap(m['Z'], *p) for p in m['sets']])
    return m


def build_model(mult=MULT):
    """FIS baku (D3-D7) dengan lebar transisi mult x akurasi sensor."""
    return _finish({
        'mult': mult,
        'inputs': {v: (np.asarray(D3[v][0], float), list(D3[v][1]), widths(v, mult)) for v in FEAT},
        'rules': RULES.copy(),
        'sets': MAMDANI_SETS.copy(), 'universe': UNIVERSE,
        'sugeno_z': SUGENO_Z.copy(), 'tsukamoto': TSUKAMOTO.copy(), 'cuts': CUTS.copy(),
    })


def _class_strength(alpha, cons):
    """Kekuatan tiap kelas = alpha terbesar di antara aturan dengan konsekuen kelas itu. (n, 4)"""
    return np.stack([alpha[:, cons == c].max(1) if (cons == c).any() else np.zeros(len(alpha))
                     for c in range(4)], 1)


def infer(X, method, mult=MULT, model=None):
    """Langkah 1-6.

    X: (n, 4) urut FEAT. method: 'mamdani' | 'sugeno' | 'tsukamoto'.
    mult: lebar transisi (diabaikan jika model diberikan). model: hasil build_model()/from_json().
    Return (indeks 0-100 atau NaN, kelas 0..3 atau -1 = NoOutput, alpha per aturan (n, 256)).
    Baris dengan input NaN (mis. salinitas tidak terukur) -> NoOutput.
    """
    if method not in METHODS:
        raise ValueError(f'method harus salah satu dari {METHODS}, bukan {method!r}')
    m = model if model is not None else build_model(mult)
    X = np.atleast_2d(np.asarray(X, float))
    if X.shape[1] != len(FEAT):
        raise ValueError(f'X harus (n, 4) dengan urutan {FEAT}')
    MU = np.stack([_fuzzify(*m['inputs'][v], X[:, i]) for i, v in enumerate(FEAT)], 1)   # Langkah 1
    R = m['rules']
    alpha = np.min(np.stack([MU[:, i, R[:, i]] for i in range(4)]), 0)                    # Langkah 2: AND = min
    alpha[np.isnan(X).any(1)] = 0.0
    cons, total = R[:, 4], alpha.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        if method == 'mamdani':
            strength = _class_strength(alpha, cons)
            agg = np.max(np.minimum(strength[:, :, None], m['out_sets'][None]), 1)   # Langkah 3-4: potong (min), gabung (max)
            index = (agg * m['Z']).sum(1) / agg.sum(1)                              # Langkah 5: centroid
        else:
            if method == 'sugeno':
                z = m['sugeno_z'][cons][None, :]                                    # Langkah 3: konstanta
            else:
                # Langkah 3: z = mu^-1(alpha). C-order supaya urutan penjumlahan sama dengan template §7.3
                z = np.ascontiguousarray(m['tsukamoto'][cons, 0] + m['tsukamoto'][cons, 1] * alpha)
            index = (alpha * z).sum(1) / total                                      # Langkah 4-5: rata-rata berbobot
    index = np.where(total > 0, index, np.nan)
    cls = np.where(np.isnan(index), -1, np.searchsorted(m['cuts'], np.nan_to_num(index), side='right'))  # Langkah 6
    return index, cls, alpha


def class_argmax(alpha, model=None):
    """D7 class_argmax: kelas dengan kekuatan aturan terbesar, -1 jika tidak ada aturan aktif.
    Jika seri, dipilih kelas yang lebih buruk (indeks terkecil)."""
    cons = (model if model is not None else {'rules': RULES})['rules'][:, 4]
    alpha = np.atleast_2d(alpha)
    return np.where(alpha.sum(1) > 0, _class_strength(alpha, cons).argmax(1), -1)


def class_names(cls):
    """Indeks kelas -> teks persis CL; -1 -> 'NoOutput'."""
    return np.array([CL[c] if c >= 0 else NO_OUTPUT for c in np.atleast_1d(cls)], dtype=object)


def assess(x, method='mamdani', mult=MULT, model=None):
    """Satu input (do, ph, temp, sal) -> hasil lengkap yang bisa dijelaskan (laporan/dashboard)."""
    m = model if model is not None else build_model(mult)
    x = np.asarray(x, float).reshape(1, len(FEAT))
    index, cls, alpha = infer(x, method, model=m)
    R, a = m['rules'], alpha[0]
    fired = sorted(np.flatnonzero(a > 0), key=lambda r: (-a[r], r))
    return {
        'input': dict(zip(FEAT, x[0].tolist())),
        'method': method,
        'index': None if np.isnan(index[0]) else float(index[0]),
        'class': class_names(cls)[0],
        'class_argmax': class_names(class_argmax(alpha, m))[0],
        'class_strength': dict(zip(CL, _class_strength(alpha, R[:, 4])[0].tolist())),
        'memberships': {v: dict(zip(CL, _fuzzify(*m['inputs'][v], x[:, i])[0].tolist()))
                        for i, v in enumerate(FEAT)},
        'fired_rules': [{'id': int(r),                       # indeks baris di RULES (0..255)
                         'if': dict(zip(FEAT, (CL[k] for k in R[r, :4]))),
                         'then': CL[R[r, 4]],
                         'alpha': float(a[r])} for r in fired],
    }


def to_json(path=None, method='mamdani', mult=MULT, experiment_id=None, model=None):
    """Export FIS lengkap (MF, aturan, sisi output, cut point) -> dict; ditulis ke path jika diberikan.
    Simpan di results/models/<experiment_id>.json. Dimuat ulang dengan from_json() -> angka persis sama."""
    if method not in METHODS:
        raise ValueError(f'method harus salah satu dari {METHODS}, bukan {method!r}')
    m = model if model is not None else build_model(mult)
    d = {
        'format': FORMAT,
        'experiment_id': experiment_id or f'S3-fixed-{method}',
        'system': 'fixed_fis',
        'method': method,
        'classes': CL,
        'features': FEAT,
        'mult': m.get('mult'),
        'sensor_accuracy': ACC,
        'inputs': {v: {'thresholds': t.tolist(),
                       'regions': [CL[c] for c in regions],
                       'widths': w.tolist()}
                   for v, (t, regions, w) in m['inputs'].items()},
        'membership': ('Pita transisi linear selebar w berpusat di tiap ambang t (mu = 0,5 di t); '
                       'wilayah j di antara ambang j-1 dan j; mu label = jumlah mu wilayahnya (D4).'),
        'and': 'min',
        'rules': [[CL[k] for k in r] for r in m['rules']],   # [do, ph, temp, sal, konsekuen]
        'output': {
            'universe': list(m['universe']),
            'mamdani_sets': {c: p.tolist() for c, p in zip(CL, m['sets'])},
            'implication': 'min', 'aggregation': 'max', 'defuzzification': 'centroid',
            'sugeno_z': dict(zip(CL, m['sugeno_z'].tolist())),
            'tsukamoto_z': {c: {'a': a, 'b': b} for c, (a, b) in zip(CL, m['tsukamoto'].tolist())},
            'cuts': m['cuts'].tolist(),
        },
    }
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding='utf-8')
    return d


def from_json(src):
    """Muat FIS dari file JSON (path) atau dict hasil to_json(). Return model untuk infer(..., model=)."""
    d = src if isinstance(src, dict) else json.loads(Path(src).read_text(encoding='utf-8'))
    if d.get('format') != FORMAT:
        raise ValueError(f"format JSON tidak dikenal: {d.get('format')!r}")
    if d['classes'] != CL or d['features'] != FEAT:
        raise ValueError('urutan classes/features di JSON berbeda dengan CL/FEAT')
    k = {c: i for i, c in enumerate(CL)}
    o = d['output']
    return _finish({
        'method': d['method'],
        'mult': d.get('mult'),
        'inputs': {v: (np.asarray(d['inputs'][v]['thresholds'], float),
                       [k[c] for c in d['inputs'][v]['regions']],
                       np.asarray(d['inputs'][v]['widths'], float)) for v in FEAT},
        'rules': np.array([[k[c] for c in r] for r in d['rules']], dtype=int),
        'sets': np.array([o['mamdani_sets'][c] for c in CL], float),
        'universe': tuple(o['universe']),
        'sugeno_z': np.array([o['sugeno_z'][c] for c in CL], float),
        'tsukamoto': np.array([[o['tsukamoto_z'][c]['a'], o['tsukamoto_z'][c]['b']] for c in CL], float),
        'cuts': np.asarray(o['cuts'], float),
    })
