"""FIS versi paper (Santi dkk., 2026) untuk S1: audit & reproduksi.

Pemilik: Arfy. Sumber:
- MF   : Gambar 2-5 paper, dibaca sebagai trapesium (Roadmap §8 D8).
- Rules: Tabel 2 paper, 68 aturan, disalin apa adanya (urutan sama dengan paper).
- Sisi output: Roadmap §8 D6, diimpor dari src/fis_fixed.py (paper tidak mempublikasikannya).

Input di-clip ke semesta yang digambar (meniru scikit-fuzzy) supaya perilaku paper tereproduksi.
Ini HANYA untuk FIS paper; FIS diperbaiki tidak boleh clip (lihat Roadmap §7.4).
"""
import json

import numpy as np

CL = ['Very Bad', 'Bad', 'Medium', 'Good']      # urutan kelas baku (indeks 0..3)
VB, B, M, G = range(4)
FEAT = ['do', 'ph', 'temp', 'sal']              # urutan fitur baku

INF = np.inf

# ---------------------------------------------------------------------------
# D8: MF paper (a, b, c, d) per label, urutan CL. -inf/inf = bahu.
# ---------------------------------------------------------------------------
MF_PAPER = {
    'do':   [(-INF, -INF, 2.0, 5.0), (4.0, 5.0, 6.0, 8.0), (7.0, 8.0, 9.0, 11.0), (10.0, 12.0, INF, INF)],
    'ph':   [(-INF, -INF, 6.8, 7.0), (6.8, 7.0, 7.4, 7.5), (7.4, 7.5, 8.0, 8.5), (8.0, 8.5, INF, INF)],
    'temp': [(-INF, -INF, 18.0, 20.0), (18.0, 20.0, 25.0, 28.0), (25.0, 28.0, 32.0, 35.0), (32.0, 35.0, INF, INF)],
    'sal':  [(-INF, -INF, 2.0, 5.0), (4.0, 5.0, 10.0, 15.0), (10.0, 15.0, 25.0, 30.0), (25.0, 30.0, INF, INF)],
}
UNIVERSE = {'do': (0.0, 14.0), 'ph': (6.0, 10.0), 'temp': (18.0, 40.0), 'sal': (0.0, 40.0)}

# ---------------------------------------------------------------------------
# Tabel 2 paper: (DO, pH, Temp, Salinity) -> Classification. 68 aturan.
# ---------------------------------------------------------------------------
_L = {'VB': VB, 'B': B, 'M': M, 'G': G}
_TABLE2 = """
G G G G G
G G G M G
G G M G G
G G M M M
G G B G M
G G B M M
G G VB M B
G M G G G
G M G M G
G M M G M
G M M M M
G M B G B
G M B M M
G B M G B
G B M M B
G B VB G B
G B VB M VB
G VB VB G VB
G VB VB M VB
M G G G G
M G G M M
M G M G M
M G M M M
M G B G B
M G B M M
M M G G M
M M G M M
M M M G M
M M M M M
M M B G M
M M B M B
M B G G M
M B G M B
M B M G B
M B M M B
M B B G B
M B B M B
M VB VB G VB
M VB VB M VB
B G M M B
B M G G M
B M G M B
B M M G B
B M M M B
B M B M B
B M VB G VB
B M VB M VB
B B G G B
B B G M B
B B M M B
B B B G B
B B B M B
B VB VB G VB
B VB VB M VB
VB M M M VB
VB B G G B
VB B G M VB
VB B M G VB
VB B B G VB
VB B B M VB
VB VB G G VB
VB VB G M VB
VB VB M G VB
VB VB M M VB
VB VB B G VB
VB VB B M VB
VB VB VB G VB
VB VB VB M VB
"""
RULES_PAPER = np.array([[_L[t] for t in line.split()] for line in _TABLE2.strip().splitlines()])
assert RULES_PAPER.shape == (68, 5)

# ---------------------------------------------------------------------------
# D6: sisi output diimpor dari FIS diperbaiki (src/fis_fixed.py, Elyne), supaya
# FIS paper dan FIS diperbaiki dijamin memakai sisi output yang identik.
# ---------------------------------------------------------------------------
from .fis_fixed import CUTS, MAMDANI_SETS, OUT_SETS, SUGENO_Z, TSUKAMOTO, UNIVERSE as OUT_UNIVERSE, Z, tsukamoto_z  # noqa: E402


def trap(z, a, b, c, d):
    """Trapesium input (a, b, c, d); a = b = -inf atau c = d = inf berarti bahu (MF paper D8)."""
    z = np.asarray(z, float)
    with np.errstate(invalid='ignore', divide='ignore'):
        left = np.ones_like(z) if b <= a or np.isinf(a) else (z - a) / (b - a)
        right = np.ones_like(z) if d <= c or np.isinf(d) else (d - z) / (d - c)
    return np.clip(np.minimum(left, right), 0, 1)


# ---------------------------------------------------------------------------
# Inferensi
# ---------------------------------------------------------------------------
def fuzzify_paper(var, x, clip=True):
    """Langkah 1. x: (n,) -> mu: (n, 4) urut CL. Tidak Ruspini (jumlah mu bisa != 1)."""
    x = np.asarray(x, float)
    if clip:
        x = np.clip(x, *UNIVERSE[var])
    return np.stack([trap(x, *abcd) for abcd in MF_PAPER[var]], 1)


def infer_paper(X, method, rules=RULES_PAPER, clip=True):
    """X: (n, 4) urut FEAT. Return (indeks 0-100 atau NaN, kelas 0..3 atau -1 = NoOutput, alpha (n, n_rules))."""
    X = np.atleast_2d(np.asarray(X, float))
    MU = np.stack([fuzzify_paper(v, X[:, i], clip) for i, v in enumerate(FEAT)], 1)   # (n, 4 fitur, 4 label)
    alpha = np.min(np.stack([MU[:, i, rules[:, i]] for i in range(4)]), 0)           # Langkah 2: AND = min
    cons, total = rules[:, 4], alpha.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        if method == 'mamdani':
            strength = class_strength(alpha, cons)
            agg = np.max(np.minimum(strength[:, :, None], OUT_SETS[None]), 1)          # Langkah 3-4
            index = (agg * Z).sum(1) / agg.sum(1)                                        # Langkah 5: centroid
        elif method in ('sugeno', 'tsukamoto'):
            z = SUGENO_Z[cons][None, :] if method == 'sugeno' else tsukamoto_z(cons[None, :], alpha)
            index = (alpha * z).sum(1) / total                                          # Langkah 4-5
        else:
            raise ValueError(f'method tidak dikenal: {method}')
    index = np.where(total > 0, index, np.nan)
    cls = np.where(np.isnan(index), -1, np.searchsorted(CUTS, np.nan_to_num(index), side='right'))  # Langkah 6
    return index, cls, alpha


def class_strength(alpha, cons):
    """Kekuatan tiap kelas = max alpha aturan dengan konsekuen kelas itu. (n, 4)."""
    return np.stack([alpha[:, cons == c].max(1) if (cons == c).any() else np.zeros(len(alpha))
                     for c in range(4)], 1)


def class_argmax(alpha, cons=RULES_PAPER[:, 4]):
    """Kelas dengan kekuatan aturan terbesar (untuk S5); -1 jika tidak ada aturan aktif."""
    s = class_strength(alpha, cons)
    return np.where(s.max(1) > 0, s.argmax(1), -1)


# ---------------------------------------------------------------------------
# Pemeriksaan rule base (S1 langkah 2)
# ---------------------------------------------------------------------------
def rule_coverage(rules=RULES_PAPER):
    """Jumlah kombinasi anteseden unik dari 4^4 = 256."""
    return len({tuple(r[:4]) for r in rules}), 4 ** 4


def monotonicity_violations(rules=RULES_PAPER):
    """Pasangan aturan yang beda tepat satu level di tepat satu input, tetapi input yang lebih baik
    memberi kelas yang lebih buruk. Return list (aturan_lebih_buruk, aturan_lebih_baik) sebagai indeks 0-based."""
    out = []
    for i, ri in enumerate(rules):
        for j, rj in enumerate(rules):
            d = rj[:4] - ri[:4]
            if (np.abs(d).sum() == 1) and d.max() == 1 and rj[4] < ri[4]:
                out.append((i, j))
    return out


def looser_than_worst(rules=RULES_PAPER):
    """Indeks aturan yang konsekuennya lebih baik dari input terburuknya (melanggar logika worst-case)."""
    return np.where(rules[:, 4] > rules[:, :4].min(1))[0]


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def to_json(path=None):
    """Simpan FIS paper lengkap (MF, aturan, sisi output, cut point) sebagai JSON."""
    def enc(v):
        return None if np.isinf(v) else float(v)
    model = {
        'system': 'paper_fis',
        'source': 'Santi dkk. (2026), J-TIT 13(1); MF Gambar 2-5, rules Tabel 2; sisi output Roadmap D6',
        'classes': CL,
        'features': FEAT,
        'clip_to_universe': True,
        'universe': UNIVERSE,
        'membership_functions': {v: {CL[k]: [enc(p) for p in abcd] for k, abcd in enumerate(mfs)}
                                 for v, mfs in MF_PAPER.items()},
        'rules': [{**{f: CL[r[i]] for i, f in enumerate(FEAT)}, 'class': CL[r[4]]} for r in RULES_PAPER],
        'output': {
            'source': 'src/fis_fixed.py (D6)',
            'universe': list(OUT_UNIVERSE),
            'mamdani_sets': {CL[k]: np.asarray(MAMDANI_SETS[k], float).tolist() for k in range(4)},
            'sugeno_z': np.asarray(SUGENO_Z, float).tolist(),
            'tsukamoto_a_b': {CL[k]: np.asarray(TSUKAMOTO[k], float).tolist() for k in range(4)},
            'tsukamoto_formula': 'z = a + b * alpha',
            'cuts': np.asarray(CUTS, float).tolist(),
        },
    }
    if path is not None:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(model, f, indent=2, ensure_ascii=False)
    return model
