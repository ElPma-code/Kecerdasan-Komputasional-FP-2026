"""S2 - Audit data & quality control (pemilik: Toriq).

Fungsi publik:
    load(path)                 -> DataFrame mentah + timestamp WIB + ID sesi
    session_summary(df)        -> ringkasan per sesi
    qc(df)                     -> DataFrame + kolom sal_raw, qc_flag (aturan D2)
    label_standard(df)         -> Series label D3 (worst-case 4 parameter)
    label_upper_bound(df)      -> Series label worst-case 3 parameter (tanpa salinitas), bahan T2
    paper_style_preprocess(df) -> preprocessing ala paper (interpolasi semua salinitas 0, tanpa QC)
    build_real_qc(path)        -> DataFrame final dengan kolom D1

Definisi baku mengikuti Source/roadmap/Roadmap.md §8 (D1, D2, D3). Jangan ubah angka
tanpa kesepakatan grup.
"""
import numpy as np
import pandas as pd

CL = ['Very Bad', 'Bad', 'Medium', 'Good']      # urutan kelas baku (indeks 0..3)
VB, B, M, G = range(4)
FEAT = ['do', 'ph', 'temp', 'sal']              # urutan fitur baku

RAW_PATH = 'data/raw/Data Sampling Pengmas 2024_bulan 5-12 - Sheet1.csv'
OUT_PATH = 'data/processed/real_qc.csv'
D1_COLS = ['row_id', 'timestamp', 'session', 'do', 'ph', 'temp', 'sal', 'sal_raw', 'qc_flag', 'label_std']
QC_FLAGS = ['ok', 'imputed', 'sal_missing', 'rejected_implausible', 'rejected_stuck']

SESSION_GAP_H = 2          # jeda > 2 jam = sesi baru

# D2 - quality control
PLAUSIBLE = {'ph': (4, 11), 'temp': (15, 40), 'do': (0, 20)}
STUCK_MIN_RUN = 10         # >= 10 nilai pH identik berturut-turut dalam satu sesi
MAX_SAL_GAP = 3            # salinitas 0 diimputasi hanya jika celah <= 3 pembacaan di dalam sesi

# D3 - ambang standar yang diperbaiki (urut naik) dan kelas tiap wilayah di antara ambang
D3 = {
    'do':   ([2.5, 4.0, 5.0],                [VB, B, M, G]),
    'ph':   ([7.0, 7.2, 7.5, 8.5, 8.8, 9.5], [VB, B, M, G, M, B, VB]),
    'temp': ([24, 26, 28, 32, 33, 35],       [VB, B, M, G, M, B, VB]),
    'sal':  ([5, 10, 15, 30, 35, 40],        [VB, B, M, G, M, B, VB]),
}


def load(path=RAW_PATH):
    """Urutan kolom di file: Tanggal format, Suhu, Oksigen, Salinitas, pH, lalu 5 kolom kosong."""
    df = pd.read_csv(path, decimal=',').iloc[:, :5]
    df.columns = ['timestamp', 'temp', 'do', 'sal', 'ph']
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True).dt.tz_convert('Asia/Jakarta')
    df = df.sort_values('timestamp').reset_index(drop=True)
    gap = df['timestamp'].diff().dt.total_seconds().fillna(np.inf)
    df['session'] = (gap > SESSION_GAP_H * 3600).cumsum()          # sesi 1..19
    df.insert(0, 'row_id', np.arange(len(df)))
    return df[['row_id', 'timestamp', 'session'] + FEAT]


def session_summary(df):
    """Ringkasan per sesi: mulai, selesai, durasi, jumlah record, median tiap variabel, porsi salinitas 0."""
    g = df.groupby('session')
    out = pd.DataFrame({
        'mulai': g['timestamp'].min(),
        'selesai': g['timestamp'].max(),
        'n': g.size(),
    })
    out['durasi_menit'] = ((out['selesai'] - out['mulai']).dt.total_seconds() / 60).round(1)
    for v in FEAT:
        out[f'median_{v}'] = g[v].median().round(3)
    out['porsi_sal0'] = g['sal'].apply(lambda s: (s == 0).mean()).round(3)
    out['porsi_ph_lt4'] = g['ph'].apply(lambda s: (s < 4).mean()).round(3)
    if 'qc_flag' in df:
        flags = pd.crosstab(df['session'], df['qc_flag']).reindex(columns=QC_FLAGS, fill_value=0)
        out = out.join(flags)
    return out


def _run_length(s, session):
    """Panjang run nilai identik berturut-turut, dihitung di dalam satu sesi."""
    new_run = (s != s.shift()) | (session != session.shift())
    rid = new_run.cumsum()
    return s.groupby(rid).transform('size')


def qc(df):
    """D2. Urutan: plausibilitas -> sensor macet (pH) -> salinitas 0.

    Record rejected_* tidak boleh diklasifikasikan. Nilai mustahil tidak di-clip.
    """
    df = df.copy()
    df['sal_raw'] = df['sal']
    flag = pd.Series('ok', index=df.index, dtype=object)

    # 1. Plausibilitas
    bad = pd.Series(False, index=df.index)
    for v, (lo, hi) in PLAUSIBLE.items():
        bad |= (df[v] < lo) | (df[v] > hi)
    flag[bad] = 'rejected_implausible'

    # 2. Sensor macet: >= 10 nilai pH identik berturut-turut dalam satu sesi
    stuck = (_run_length(df['ph'], df['session']) >= STUCK_MIN_RUN) & (flag == 'ok')
    flag[stuck] = 'rejected_stuck'

    # 3. Salinitas 0: imputasi linear hanya untuk celah <= 3 pembacaan di dalam sesi, diapit nilai > 0
    sal = df['sal'].where(df['sal'] != 0)
    imputed = pd.Series(False, index=df.index)
    for _, s in sal.groupby(df['session']):
        is_na = s.isna()
        if not is_na.any():
            continue
        run_len = is_na.groupby((is_na != is_na.shift()).cumsum()).transform('size')
        inside = s.ffill().notna() & s.bfill().notna()           # diapit nilai > 0 di kedua sisi
        fillable = is_na & inside & (run_len <= MAX_SAL_GAP)
        sal.loc[s.index] = s.where(~fillable, s.interpolate(method='linear', limit_area='inside'))
        imputed.loc[s.index] = fillable
    df['sal'] = sal
    ok = flag == 'ok'
    flag[ok & imputed] = 'imputed'
    flag[ok & df['sal'].isna()] = 'sal_missing'
    df['qc_flag'] = flag
    return df


def classify_param(var, x):
    """Kelas D3 untuk satu parameter. Wilayah Good inklusif di kedua ujung.

    Ambang di bawah Good memakai '>=' (DO 5 = Good, pH 7,5 = Good), ambang di atas Good
    memakai '>' (pH 8,5 = Good, 8,51 = Medium). NaN tetap NaN.
    """
    t, regions = D3[var]
    x = np.asarray(x, float)
    gi = regions.index(G)
    k = np.zeros(len(x), int)
    for j, tj in enumerate(t):
        k += (x >= tj) if j < gi else (x > tj)
    out = np.array(regions, float)[k]
    out[np.isnan(x)] = np.nan
    return out


def _worst_case(df, feats):
    per = np.stack([classify_param(v, df[v]) for v in feats])
    worst = np.min(np.where(np.isnan(per), np.inf, per), 0)
    worst[np.isnan(per).any(0)] = np.nan                  # parameter hilang -> label tidak ditentukan
    return pd.Series([CL[int(c)] if not np.isnan(c) else np.nan for c in worst],
                     index=df.index, dtype=object)


def label_standard(df):
    """D3: kelas terburuk dari keempat parameter. NaN jika ada parameter yang hilang."""
    return _worst_case(df, FEAT)


def label_upper_bound(df):
    """Bahan T2: kelas worst-case dari DO, pH, suhu saja.

    Salinitas hanya bisa memperburuk, jadi ini batas atas kelas sebenarnya.
    """
    return _worst_case(df, ['do', 'ph', 'temp'])


def paper_style_preprocess(df):
    """Meniru paper: semua salinitas 0 diinterpolasi linear terhadap waktu (lintas sesi), tanpa QC."""
    df = df.copy()
    sal = df['sal'].where(df['sal'] != 0).set_axis(df['timestamp'])
    df['sal'] = sal.interpolate(method='time').bfill().ffill().values
    return df


def build_real_qc(path=RAW_PATH):
    """Pipeline S2 lengkap -> DataFrame dengan kolom D1.

    label_std hanya diisi untuk record ok/imputed; record lain kosong (lihat keputusan T2).
    """
    df = qc(load(path))
    usable = df['qc_flag'].isin(['ok', 'imputed'])
    df['label_std'] = label_standard(df).where(usable)
    return df[D1_COLS]


def save_real_qc(df, path=OUT_PATH):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = df.copy()
    out['timestamp'] = out['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S.%f%z')
    out.to_csv(path, index=False)
    return path
