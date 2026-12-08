"""Uji unit src/fis_fixed.py (Roadmap §9 S3 langkah 2). Jalankan dari root repo: pytest tests/

Target S3: Ruspini, 256/256 aturan, 0 pelanggaran monotonisitas, 0% grid tanpa output,
kasus kewajaran 7/7, contoh §6.2 = 69,97 / 67,86 / 61,06. Tes data asli dilewati sampai
data/processed/real_qc.csv (S2, Toriq) ada.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import fis_fixed as F  # noqa: E402
from src.fis_fixed import CL, FEAT, METHODS, VB, B, M, G  # noqa: E402

EXAMPLE = [5.2, 7.45, 29, 20]                                   # contoh hitung §6.2
SANITY = {                                                      # D9: input (do, ph, temp, sal) -> harapan
    'K1': ([6.0, 8.0, 30, 25], G), 'K2': ([4.5, 8.0, 30, 25], M), 'K3': ([6.0, 8.0, 25, 25], B),
    'K4': ([1.5, 8.0, 30, 25], VB), 'K5': ([6.0, 6.5, 30, 25], VB), 'K6': ([6.0, 8.0, 20, 25], VB),
    'K7': ([6.0, 8.0, 30, 2], VB),
}


def d10_grid():
    """D10: 21 titik per variabel, 194.481 titik."""
    axes = [np.linspace(2, 10, 21), np.linspace(6.5, 9.5, 21), np.linspace(24, 34, 21), np.linspace(0, 35, 21)]
    return np.stack([a.ravel() for a in np.meshgrid(*axes, indexing='ij')], 1)


def random_inputs(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(0, 12, n), rng.uniform(4, 11, n), rng.uniform(15, 40, n), rng.uniform(0, 50, n)]


def crisp_label(X):
    """Label standar D3 (worst-case), ditulis terpisah dari fuzzify sebagai pembanding."""
    per_var = []
    for i, v in enumerate(FEAT):
        t, regions = F.D3[v]
        good = regions.index(G)
        k = sum((X[:, i] >= tk) if j < good else (X[:, i] > tk) for j, tk in enumerate(t))
        per_var.append(np.asarray(regions)[k])
    return np.min(per_var, 0)


# ---------------------------------------------------------------- D3, D4: ambang dan lebar transisi

def test_d3_matches_roadmap_table():
    assert F.D3 == {
        'do':   ([2.5, 4.0, 5.0],                [VB, B, M, G]),
        'ph':   ([7.0, 7.2, 7.5, 8.5, 8.8, 9.5], [VB, B, M, G, M, B, VB]),
        'temp': ([24, 26, 28, 32, 33, 35],       [VB, B, M, G, M, B, VB]),
        'sal':  ([5, 10, 15, 30, 35, 40],        [VB, B, M, G, M, B, VB]),
    }


def test_widths_match_d4_table():
    expected = {'do': [0.9, 0.9, 0.9], 'ph': [0.2, 0.2, 0.3, 0.3, 0.3, 0.3],
                'temp': [1.5, 1.5, 1.5, 1.0, 1.0, 1.5], 'sal': [3.0] * 6}
    for v, w in expected.items():
        np.testing.assert_allclose(F.widths(v), w)


# ---------------------------------------------------------------- Langkah 1: fungsi keanggotaan

@pytest.mark.parametrize('mult', [0, 0.5, 1, 2, 3])
@pytest.mark.parametrize('var', FEAT)
def test_ruspini_partition(var, mult):
    x = np.linspace(-5, 60, 130_001)
    mu = F.fuzzify(var, x, mult)
    assert mu.min() >= 0 and mu.max() <= 1
    np.testing.assert_allclose(mu.sum(1), 1.0, atol=1e-12)


@pytest.mark.parametrize('var', FEAT)
def test_half_membership_exactly_at_threshold(var):
    t, regions = F.D3[var]
    mu = F.fuzzify(var, t)
    for k in range(len(t)):
        expected = np.zeros(4)
        expected[regions[k]] += 0.5
        expected[regions[k + 1]] += 0.5
        np.testing.assert_allclose(mu[k], expected, atol=1e-12)


# ---------------------------------------------------------------- D5: rule base

def test_rule_base_complete_and_worst_case():
    assert F.RULES.shape == (256, 5)
    assert len({tuple(r[:4]) for r in F.RULES}) == 256
    assert (F.RULES[:, 4] == F.RULES[:, :4].min(1)).all()


def test_no_monotonicity_violations():
    cons = {tuple(r[:4]): r[4] for r in F.RULES}
    violations = 0
    for ante, c in cons.items():
        for i in range(4):
            if ante[i] < G:
                better = list(ante)
                better[i] += 1
                violations += cons[tuple(better)] < c
    assert violations == 0


# ---------------------------------------------------------------- Langkah 1-6: contoh §6.2

def test_example_6_2_memberships():
    np.testing.assert_allclose(F.fuzzify('do', [5.2])[0], [0, 0, 0.25 / 0.9, 0.65 / 0.9], atol=1e-12)
    np.testing.assert_allclose(F.fuzzify('ph', [7.45])[0], [0, 0, 2 / 3, 1 / 3], atol=1e-12)
    np.testing.assert_allclose(F.fuzzify('temp', [29])[0], [0, 0, 0, 1])
    np.testing.assert_allclose(F.fuzzify('sal', [20])[0], [0, 0, 0, 1])


@pytest.mark.parametrize('method,expected', [('mamdani', 69.97), ('sugeno', 67.86), ('tsukamoto', 61.06)])
def test_example_6_2_index_and_class(method, expected):
    index, cls, alpha = F.infer(np.array([EXAMPLE]), method)
    assert round(float(index[0]), 2) == expected
    assert cls[0] == M
    assert F.class_argmax(alpha)[0] == M


def test_example_6_2_fired_rules():
    r = F.assess(EXAMPLE, 'mamdani')
    fired = [(f['if']['do'], f['if']['ph'], f['then'], round(f['alpha'], 3)) for f in r['fired_rules']]
    assert fired == [('Good', 'Medium', 'Medium', 0.667), ('Good', 'Good', 'Good', 0.333),   # urut alpha, lalu id
                     ('Medium', 'Medium', 'Medium', 0.278), ('Medium', 'Good', 'Medium', 0.278)]
    assert r['class'] == r['class_argmax'] == 'Medium'
    assert round(r['index'], 2) == 69.97
    for v in FEAT:
        assert sum(r['memberships'][v].values()) == pytest.approx(1.0)


# ---------------------------------------------------------------- D9, D10: kewajaran dan grid

@pytest.mark.parametrize('method', METHODS)
def test_sanity_cases_7_of_7(method):
    X = np.array([x for x, _ in SANITY.values()], float)
    expected = np.array([c for _, c in SANITY.values()])
    _, cls, _ = F.infer(X, method)
    assert list(F.class_names(cls)) == [CL[c] for c in expected]


@pytest.mark.parametrize('method', METHODS)
def test_review_extra_cases(method):
    """Tambahan dari review D9: berbahaya tidak boleh Good; salinitas rendah dan pH mematikan harus ada output."""
    _, cls, _ = F.infer(np.array([[12, 9.8, 37, 35], [6, 8.0, 30, 5], [12, 6.0, 35, 30]], float), method)
    assert cls[0] != G
    assert (cls[1:] >= 0).all()


@pytest.mark.parametrize('method', METHODS)
def test_grid_has_no_missing_output(method):
    X = d10_grid()
    assert len(X) == 194_481
    for s in range(0, len(X), 25_000):
        _, cls, _ = F.infer(X[s:s + 25_000], method)
        assert (cls >= 0).all()


# ---------------------------------------------------------------- S5 dan D7: lebar 0, NoOutput

@pytest.mark.parametrize('method', METHODS)
def test_zero_width_equals_crisp_standard(method):
    """Lebar transisi 0 -> FIS = aturan crisp D3, termasuk nilai tepat di ambang (G7)."""
    thresholds = [np.r_[F.D3[v][0], np.mean(F.D3[v][0])] for v in FEAT]
    on_edges = np.stack([a.ravel() for a in np.meshgrid(*thresholds, indexing='ij')], 1)
    X = np.r_[random_inputs(), on_edges]
    _, cls, _ = F.infer(X, method, mult=0)
    np.testing.assert_array_equal(cls, crisp_label(X))


def test_nan_input_gives_no_output():
    X = np.array([EXAMPLE, [5.2, 7.45, 29, np.nan]])
    for method in METHODS:
        index, cls, alpha = F.infer(X, method)
        assert np.isnan(index[1]) and cls[1] == -1 and cls[0] == M
        assert list(F.class_argmax(alpha)) == [M, -1]
    assert list(F.class_names([-1, 0, 3])) == ['NoOutput', 'Very Bad', 'Good']


def test_class_argmax_tie_picks_worse_class():
    alpha = np.zeros((1, 256))
    alpha[0, [0, 255]] = 0.5                                     # aturan Very Bad dan Good sama kuat
    assert F.class_argmax(alpha)[0] == VB


# ---------------------------------------------------------------- JSON (results/models/*.json)

@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('mult', [0.5, 3.0])
def test_json_roundtrip_gives_identical_results(tmp_path, method, mult):
    path = tmp_path / f'S3-fixed-{method}.json'
    d = F.to_json(path, method=method, mult=mult)
    model = F.from_json(path)
    assert model['method'] == method and d['experiment_id'] == f'S3-fixed-{method}'
    assert F.to_json(method=method, model=model) == d
    X = np.r_[np.array([EXAMPLE]), np.array([x for x, _ in SANITY.values()]), random_inputs()]
    for a, b in zip(F.infer(X, method, mult=mult), F.infer(X, method, model=model)):
        np.testing.assert_array_equal(a, b)


def test_from_json_rejects_unknown_format():
    with pytest.raises(ValueError):
        F.from_json({'format': 'lain'})


# ---------------------------------------------------------------- Data asli (setelah S2 selesai)

REAL_QC = ROOT / 'data' / 'processed' / 'real_qc.csv'


@pytest.mark.skipif(not REAL_QC.exists(), reason='menunggu data/processed/real_qc.csv dari S2')
def test_real_qc_reference_numbers():
    pd = pytest.importorskip('pandas')
    df = pd.read_csv(REAL_QC)
    df = df[df['qc_flag'].isin(['ok', 'imputed'])]
    assert len(df) == 287
    X, label = df[FEAT].to_numpy(float), df['label_std'].to_numpy()
    pred = {m: F.class_names(F.infer(X, m)[1]) for m in METHODS}
    agree = {m: round(100 * (p == label).mean(), 1) for m, p in pred.items()}
    assert agree == {'mamdani': 96.9, 'sugeno': 89.9, 'tsukamoto': 88.9}
    assert all((p != 'NoOutput').all() for p in pred.values())
    between = {(a, b): round(100 * (pred[a] == pred[b]).mean(), 1)
               for a, b in [('mamdani', 'sugeno'), ('mamdani', 'tsukamoto'), ('sugeno', 'tsukamoto')]}
    assert between == {('mamdani', 'sugeno'): 86.8, ('mamdani', 'tsukamoto'): 92.0, ('sugeno', 'tsukamoto'): 78.7}
