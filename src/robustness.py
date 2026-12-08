"""S5 — Ketahanan noise & sensitivitas desain.

Pemilik: Aira (5054251017).  Acuan: Roadmap §8 D12, §9 S5, §10 metrik.

Modul ini SENGAJA tidak bergantung pada implementasi FIS siapa pun.
Semua fungsi menerima ``predict`` berupa callable

    predict(X: pd.DataFrame) -> np.ndarray  # indeks kontinu 0..100 per baris

sehingga modul yang sama bisa dipakai untuk crisp, FIS paper, dan FIS diperbaiki
(Elyne S3 / Arfy S1) tanpa duplikasi kode.

Konvensi (Roadmap §8):
  FEAT  = ['do', 'ph', 'temp', 'sal']
  CL    = Very Bad < 25 <= Bad < 50 <= Medium < 75 <= Good      (D7)
  akurasi sensor = DO 0.3 | pH 0.1 | suhu 0.5 | salinitas 1.0   (D4, D12)
  noise: 20 perturbasi Gaussian per record, seed 42             (D12)
         varian DO kedua: seragam +-0.5 mg/L
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

FEAT: list[str] = ["do", "ph", "temp", "sal"]
CL: list[str] = ["Very Bad", "Bad", "Medium", "Good"]

SENSOR_ACC: dict[str, float] = {"do": 0.3, "ph": 0.1, "temp": 0.5, "sal": 1.0}
N_PERTURB: int = 20
SEED: int = 42
CUTS: tuple[float, float, float] = (25.0, 50.0, 75.0)
SPIKE: float = 20.0  # lonjakan indeks yang dianggap besar (Roadmap §9 S5)

# Titik tengah kelas (D6) — dipakai sebagai "indeks" sistem crisp.
CLASS_MID: dict[str, float] = {"Very Bad": 12.5, "Bad": 37.5, "Medium": 62.5, "Good": 87.5}

# Ambang standar yang diperbaiki (D3), urut naik.
THRESH: dict[str, list[float]] = {
    "do": [2.5, 4.0, 5.0],
    "ph": [7.0, 7.2, 7.5, 8.5, 8.8, 9.5],
    "temp": [24.0, 26.0, 28.0, 32.0, 33.0, 35.0],
    "sal": [5.0, 10.0, 15.0, 30.0, 35.0, 40.0],
}

# Wilayah D3 per variabel: kelas tiap interval di antara ambang (urut naik).
_REGION: dict[str, list[str]] = {
    "do": ["Very Bad", "Bad", "Medium", "Good"],
    "ph": ["Very Bad", "Bad", "Medium", "Good", "Medium", "Bad", "Very Bad"],
    "temp": ["Very Bad", "Bad", "Medium", "Good", "Medium", "Bad", "Very Bad"],
    "sal": ["Very Bad", "Bad", "Medium", "Good", "Medium", "Bad", "Very Bad"],
}


# ----------------------------------------------------------------------------
# Klasifikasi indeks  <->  kelas
# ----------------------------------------------------------------------------
def class_from_index(index, cuts: Sequence[float] = CUTS) -> np.ndarray:
    """D7: indeks kontinu -> label kelas. <25 VB | 25-50 Bad | 50-75 Medium | >=75 Good."""
    idx = np.asarray(index, dtype=float)
    lo, mid, hi = cuts
    fin = np.isfinite(idx)
    out = np.full(idx.shape, "NoOutput", dtype=object)   # D7: sum alpha = 0 -> NoOutput
    out[fin] = CL[0]
    out[fin & (idx >= lo) & (idx < mid)] = CL[1]
    out[fin & (idx >= mid) & (idx < hi)] = CL[2]
    out[fin & (idx >= hi)] = CL[3]
    return out


def index_from_class(labels: Iterable[str]) -> np.ndarray:
    """Kelas -> titik tengah kelas. Untuk crisp setiap perubahan kelas = lonjakan 25 poin."""
    return np.array([CLASS_MID[str(c)] for c in labels], dtype=float)


def class_from_thresholds(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """D3: kelas standar per record = kelas TERBURUK dari 4 parameter.

    Duplikat sengaja dari ``data_qc.label_standard`` (milik S2/Toriq) supaya S5 bisa
    menguji sistem crisp secara mandiri. Sumber resmi tetap modul S2 — kalau berbeda,
    modul S2 yang dipakai dan file ini dilaporkan sebagai bug.
    """
    Xa = _as_array(X)
    worst = np.full(len(Xa), 0, dtype=int)  # 0 = Good ... 3 = Very Bad
    order = {c: i for i, c in enumerate(CL)}  # 0 VB .. 3 Good
    for j, f in enumerate(FEAT):
        edges = np.array(THRESH[f], dtype=float)
        region = np.searchsorted(edges, Xa[:, j], side="right")  # 0..len(edges)
        cls = np.array([_REGION[f][r] for r in region], dtype=object)
        rank = np.array([3 - order[c] for c in cls], dtype=int)  # VB=3 .. Good=0
        worst = np.maximum(worst, rank)
    return np.array([CL[3 - r] for r in worst], dtype=object)


# ----------------------------------------------------------------------------
# D12 — perturbasi noise sensor
# ----------------------------------------------------------------------------
def perturb(
    X: pd.DataFrame | np.ndarray,
    n: int = N_PERTURB,
    seed: int = SEED,
    mode: str = "gaussian",
) -> np.ndarray:
    """D12. Kembalikan array shape ``(n, m, 4)``; urutan fitur = ``FEAT``.

    mode='gaussian'  : noise ~ N(0, sigma_f) dengan sigma_f = akurasi sensor (D12).
    mode='uniform_do' : DO ~ Uniform(-0.5, +0.5) (resolusi data 1 mg/L), parameter lain Gaussian.
    """
    Xa = _as_array(X).astype(float)
    rng = np.random.default_rng(seed)
    sigma = np.array([SENSOR_ACC[f] for f in FEAT], dtype=float)
    if mode not in ("gaussian", "uniform_do"):
        raise ValueError(f"mode tidak dikenal: {mode}")
    noise = rng.normal(0.0, 1.0, size=(n, Xa.shape[0], Xa.shape[1])) * sigma
    if mode == "uniform_do":
        k = FEAT.index("do")
        noise[:, :, k] = rng.uniform(-0.5, 0.5, size=(n, Xa.shape[0]))
    return Xa[None, :, :] + noise


def perturbed_frames(
    X: pd.DataFrame | np.ndarray, n: int = N_PERTURB, seed: int = SEED, mode: str = "gaussian"
) -> list[pd.DataFrame]:
    """Sama dengan :func:`perturb` tetapi langsung berupa list DataFrame (siap masuk ``predict``)."""
    arr = perturb(X, n=n, seed=seed, mode=mode)
    return [pd.DataFrame(arr[r], columns=FEAT) for r in range(arr.shape[0])]


# ----------------------------------------------------------------------------
# Metrik ketahanan noise (S5 butir 1)
# ----------------------------------------------------------------------------
def flip_rate(
    base_class: Sequence[str],
    pert_class: np.ndarray,
    index_base: Sequence[float] | None = None,
    index_pert: np.ndarray | None = None,
    spike: float = SPIKE,
) -> dict:
    """Ringkas satu sistem.

    base_class : label kelas tanpa noise, shape (m,)
    pert_class : label kelas tiap perturbasi, shape (n, m)
    index_*    : indeks kontinu (opsional). Untuk crisp pakai :func:`index_from_class`
                 sehingga |delta| selalu kelipatan 25.
    """
    bc = np.asarray(base_class, dtype=object)
    pc = np.asarray(pert_class, dtype=object)
    flipped = pc != bc[None, :]
    per_record = flipped.mean(axis=0)

    res = {
        "flip_rate": float(flipped.mean()),
        "per_record_flip_prob": per_record,
        "n_perturb": int(pc.shape[0]),
        "n": int(pc.shape[1]),
    }
    # flip rate terkondisi: hanya baris yang PUNYA output tanpa noise (coverage bisa < 1,
    # mis. FIS paper 18% -> membandingkan flip rate mentah akan menyesatkan)
    if index_base is not None:
        fin = np.isfinite(np.asarray(index_base, float))
        res["n_covered"] = int(fin.sum())
        res["flip_rate_covered"] = float(flipped[:, fin].mean()) if fin.any() else np.nan
    else:
        res["n_covered"] = int(len(bc))
        res["flip_rate_covered"] = res["flip_rate"]

    if index_base is not None and index_pert is not None:
        ib = np.asarray(index_base, float)
        ip = np.asarray(index_pert, float)
        ok = np.isfinite(ib)[None, :] & np.isfinite(ip)          # abaikan pasangan NaN (NoOutput)
        d = np.where(ok, np.abs(ip - ib[None, :]), np.nan)
        import warnings
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            res["mean_abs_delta_index"] = float(np.nanmean(d)) if ok.any() else np.nan
            res["pct_spike_ge20"] = float(np.nanmean((d >= spike).astype(float))) if ok.any() else np.nan
            res["per_record_mean_abs_delta"] = np.nanmean(d, axis=0)
        res["n_pairs_finite"] = int(ok.sum())
    return res


def robustness_report(
    predict: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame | np.ndarray,
    n: int = N_PERTURB,
    seed: int = SEED,
    mode: str = "gaussian",
    cuts: Sequence[float] = CUTS,
    crisp: bool = False,
) -> dict:
    """Jalankan alur S5 butir 1 untuk satu sistem.

    crisp=True -> indeks diabaikan, kelas dihitung dari :func:`class_from_thresholds`
    dan indeks = titik tengah kelas (Roadmap §9 S5 butir 1).
    """
    Xa = _as_array(X)
    frames = perturbed_frames(Xa, n=n, seed=seed, mode=mode)
    if crisp:
        base_cls = class_from_thresholds(Xa)
        pert_cls = np.vstack([class_from_thresholds(fr) for fr in frames])
        idx_base, idx_pert = index_from_class(base_cls), index_from_class(pert_cls.ravel()).reshape(pert_cls.shape)
    else:
        idx_base = np.asarray(predict(Xa), dtype=float)
        idx_pert = np.vstack([np.asarray(predict(fr), dtype=float) for fr in frames])
        base_cls, pert_cls = class_from_index(idx_base, cuts), class_from_index(idx_pert, cuts)
    out = flip_rate(base_cls, pert_cls, idx_base, idx_pert)
    out["index_base"] = idx_base
    out["index_pert"] = idx_pert          # disimpan untuk sensitivitas cut point (S5 butir 4)
    out["class_base"] = base_cls
    out["class_pert"] = pert_cls
    out["coverage"] = float(np.mean(np.isfinite(idx_base)))      # D7: NoOutput dilaporkan terpisah
    out["coverage_pert"] = float(np.mean(np.isfinite(idx_pert)))
    out["n_nooutput"] = int(np.sum(~np.isfinite(idx_base)))
    return out


# ----------------------------------------------------------------------------
# S5 butir 2 — flip rate per jarak ke ambang terdekat
# ----------------------------------------------------------------------------
def distance_to_threshold(X: pd.DataFrame | np.ndarray, normalized: bool = True) -> np.ndarray:
    """Jarak tiap record ke ambang D3 terdekat, di antara keempat parameter (min).

    normalized=True -> dibagi akurasi sensor parameter tsb ("berapa sigma dari ambang"),
    jadi 1.0 berarti record berjarak tepat satu noise sensor dari sebuah ambang.
    """
    Xa = _as_array(X).astype(float)
    dist = np.full(len(Xa), np.inf)
    for j, f in enumerate(FEAT):
        t = np.asarray(THRESH[f], dtype=float)
        d = np.min(np.abs(Xa[:, j, None] - t[None, :]), axis=1)
        dist = np.minimum(dist, d / SENSOR_ACC[f] if normalized else d)
    return dist


def flip_rate_by_distance(
    per_record_flip_prob: Sequence[float],
    X: pd.DataFrame | np.ndarray,
    bins: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, np.inf),
    normalized: bool = True,
) -> pd.DataFrame:
    """Tabel flip rate per bin jarak-ke-ambang (S5 butir 2)."""
    d = distance_to_threshold(X, normalized=normalized)
    df = pd.DataFrame({"dist": d, "flip": np.asarray(per_record_flip_prob, float)})
    df["bin"] = pd.cut(df["dist"], bins=list(bins), right=False)
    tab = df.groupby("bin", observed=False).agg(n=("flip", "size"), flip_rate=("flip", "mean")).reset_index()
    tab["frac"] = tab["n"] / len(df)
    return tab


# ----------------------------------------------------------------------------
# S5 butir 3 — sweep lebar transisi (pengganti optimasi, bukan tuning ke label)
# ----------------------------------------------------------------------------
def sweep(
    make_predict: Callable[[float], Callable[[pd.DataFrame], np.ndarray]],
    X: pd.DataFrame | np.ndarray,
    mults: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 3.0),
    label_std: Sequence[str] | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Sweep ``mult`` lebar pita transisi.

    ``make_predict(mult)`` disediakan pemilik mesin FIS (S3/Elyne): mult=0 -> crisp rule,
    mult=1 -> lebar pita baku D4. Kalau ``label_std`` diberikan, sekalian dihitung
    kesesuaian dengan label standar (accuracy) untuk memperlihatkan trade-off
    "makin sempit makin cocok dengan label, makin tidak stabil".
    """
    rows = []
    for m in mults:
        rep = robustness_report(make_predict(m), X, **kwargs)
        row = {"mult": float(m), "coverage": rep.get("coverage", np.nan), "flip_rate": rep["flip_rate_covered"],
               "mean_abs_delta_index": rep.get("mean_abs_delta_index", np.nan),
               "pct_spike_ge20": rep.get("pct_spike_ge20", np.nan)}
        if label_std is not None:
            row["accuracy_vs_label"] = float(np.mean(rep["class_base"] == np.asarray(label_std, dtype=object)))
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# S5 butir 4-5 — sensitivitas desain
# ----------------------------------------------------------------------------
def flip_rate_at_cuts(rep: dict, cuts: Sequence[float] = CUTS) -> float:
    """Flip rate jika cut point D7 digeser (S5 butir 4a).

    Memakai ``index_base``/``index_pert`` yang sudah disimpan :func:`robustness_report`,
    jadi tidak perlu menjalankan FIS ulang. Untuk sistem crisp nilai indeks = titik tengah
    kelas (12,5/37,5/62,5/87,5) sehingga pergeseran +-5 hanya berpengaruh bila titik tengah
    itu melewati cut point baru — keterbatasan yang disebut di laporan.
    """
    ib = np.asarray(rep["index_base"], float)
    fin = np.isfinite(ib)                       # terkondisi coverage: NoOutput tidak ikut dihitung
    if not fin.any():
        return np.nan
    bc = class_from_index(ib[fin], cuts)
    pc = class_from_index(np.asarray(rep["index_pert"], float)[:, fin], cuts)
    return float(np.mean(pc != bc[None, :]))


def flip_rate_vs_cuts(rep: dict, shifts: Sequence[Sequence[float]] = ((-5, -5, -5), (0, 0, 0), (5, 5, 5))) -> pd.DataFrame:
    """Tabel flip rate untuk beberapa setelan cut point (maks 8 baris, aman untuk disimpan)."""
    rows = []
    for sh in shifts:
        cuts = tuple(float(c) for c in (np.array(CUTS, dtype=float) + np.array(sh, dtype=float)))
        rows.append({"shift": "/".join(f"{s:+.0f}" for s in sh), "cuts": "/".join(f"{c:g}" for c in cuts),
                     "flip_rate": flip_rate_at_cuts(rep, cuts)})
    return pd.DataFrame(rows)


def classify_defuzz_then_threshold(index: Sequence[float], cuts: Sequence[float] = CUTS) -> np.ndarray:
    """Jalur A: defuzzifikasi -> indeks -> ambang D7."""
    return class_from_index(index, cuts)


def classify_argmax(strengths: np.ndarray) -> np.ndarray:
    """Jalur B: ``class_argmax`` = kelas dengan kekuatan aturan terbesar (D7).

    strengths shape (m, 4) dengan urutan kolom CL; baris tanpa aturan aktif (sum 0) -> 'NoOutput'.
    """
    S = np.asarray(strengths, dtype=float)
    out = np.array([CL[i] for i in np.argmax(S, axis=1)], dtype=object)
    out[S.sum(axis=1) == 0] = "NoOutput"
    return out


def agreement(a: Sequence[str], b: Sequence[str]) -> float:
    """Persentase record dengan kelas sama (S4/S5)."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    return float(np.mean(a == b))


def rank_systems(table: pd.DataFrame, by: str = "flip_rate") -> pd.Series:
    """Peringkat sistem menurut satu metrik. Dipakai S5 butir 4 untuk cek apakah
    peringkat berubah ketika cut point / sisi output digeser."""
    return table.set_index("system")[by].rank(method="min").sort_values()


# ----------------------------------------------------------------------------
# Util
# ----------------------------------------------------------------------------
def _as_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        missing = [f for f in FEAT if f not in X.columns]
        if missing:
            raise KeyError(f"kolom hilang: {missing}")
        return X[FEAT].to_numpy()
    return np.asarray(X)


def summarize(rep: dict, name: str) -> dict:
    """Baris siap-tulis untuk ``results/results_s5.csv`` (skema D11, kolom yang relevan)."""
    return {
        "scenario": "S5",
        "experiment_id": f"S5-{name}",
        "system": name,
        "n": rep.get("n"),
        "flip_rate": rep.get("flip_rate"),
        "mean_abs_delta_index": rep.get("mean_abs_delta_index"),
        "owner": "Aira",
        "notes": "noise D12: 20 perturbasi Gaussian, seed 42",
    }
