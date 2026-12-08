# Analisis Repo — Sudut Pandang S5 (Aira)

Status: `src/` kosong, seluruh artefak kontrak 0/8. Branch kerja **`S5`** identik dengan `main`
(belum ada satu baris kerjaan). Acuan kerja = `Source/roadmap/Roadmap.md` (65.387 char, §8 D1–D13,
§9 S1–S5, §10 metrik, §11 visualisasi).

## 1. Keadaan Git

| Item | Nilai |
|---|---|
| Branch aktif | `S5` |
| HEAD | `48d6da9 New Update` |
| `git diff main..S5` | **kosong** (branch S5 = main) |
| `S5...origin/S5` | ahead 0 / behind 0 |
| Remote | `github.com/ElPma-code/Kecerdasan-Komputasional-FP-2026` |
| File ter-track | `.DS_Store`, `README.md`, `Source/document.pdf`, `Source/FP KK SEM 3_…pdf`, `Source/roadmap/Roadmap.md`, `data/Data Sampling Pengmas 2024_bulan 5-12 - Sheet1.csv`, `notebook.ipynb` (0 B) |
| Untracked | `reports/` (dokumen analisis ini + `analisis_repo_awal.md`) |
| `.gitignore` | **tidak ada** → `.DS_Store` & `notebook.ipynb` 0 B masih ikut ter-commit |

Selisih dari §2/§13 roadmap: (a) data mentah masih di `data/`, belum `data/raw/`; (b) nama branch
`S5` ≠ pola `nama/skenario` (§13); (c) `notebook.ipynb` 0 B yang katanya "dihapus" masih ada.

## 2. Inventaris Artefak vs Roadmap

| Artefak yang dijanjikan roadmap | Ada? |
|---|---|
| `data/raw/…csv` | tidak (file di `data/`) |
| `data/processed/real_qc.csv` (D1) | **tidak** — milik S2/Toriq |
| `src/data_qc.py`, `fis_paper.py`, `fis_fixed.py`, `evaluate.py`, `robustness.py` | **0 dari 5** |
| `notebooks/S1…S5.ipynb` | 0 |
| `results/results_s1…s5.csv` | 0 (folder `results/*` kosong) |
| `results/preds/`, `results/models/`, `results/figures/` | kosong |
| `requirements.txt` | tidak ada |

Kesimpulan: repo = **kerangka kosong**, hanya paper + roadmap + CSV mentah.

## 3. Verifikasi Ulang Fakta Dataset (bukan mengutip roadmap)

Dihitung langsung dari `data/Data Sampling Pengmas 2024_bulan 5-12 - Sheet1.csv` (`decimal=','`, ts UTC→WIB):

- 994 record, **19 sesi** (jeda > 2 jam), 18 hari, 9 Mei 2024 21:56 – 7 Des 2024 17:58 WIB.
- pH 0,782 – 10,617; **153 record pH < 4**. Suhu 16,0 – 34,63 °C. Salinitas 0 – 44,35 ppt; **627 record = 0**. Tanpa NaN.
- DO hanya {4: 354, 5: 230, 6: 149, 7: 261}.

→ **Semua angka §3 roadmap cocok persis.** Roadmap §3 layak dipercaya sebagai fakta.

## 4. Uji Keterlaksanaan D2 (QC) — lembar sementara, tidak ditulis ke `src/`

Implementasi D2 apa adanya (plausibilitas pH 4–11/suhu 15–40/DO 0–20; pH identik ≥ 10 berturut = stuck;
salinitas 0 dengan celah ≤ 3 di dalam sesi → interpolasi) menghasilkan:

| Hasil | Target roadmap §8 D2 | Hasil uji |
|---|---|---|
| `rejected_implausible` | 153 | **153** |
| `rejected_stuck` | 0 | **0** |
| `sal_missing` (baris accepted) | 554 | **554** |
| ok & punya salinitas | 287 | **287** |
| sesi yang tersisa | 6 | **6** |
| `imputed` pada baris accepted | 0 | **0** |

Catatan penting: ada 7 baris yang **memenuhi** syarat interpolasi (celah 1–3 di dalam sesi 2 dan 7),
tetapi semuanya sudah berstatus `rejected_implausible` karena pH/suhu mustahil → tidak masuk hitungan
`imputed`. Jadi D2 **tidak ambigu** dan bisa direproduksi 100% — cukup dipakai sebagai self-check
modul `data_qc.py` milik Toriq.

## 5. Dependency Graph S5

S5 (§9) mengukur flip rate & sensitivitas untuk 7 sistem: crisp, FIS paper ×3, FIS diperbaiki ×3.
Input yang dibutuhkan:

| Butuh | Dari siapa | Ada? |
|---|---|---|
| `real_qc.csv` (D1, 287 baris, `label_std`, `session`) | S2 / Toriq (`data_qc.py`) | ✗ (tapi §4 membuktikan bisa dibuat) |
| Prediksi FIS paper (68 aturan, D8) | S1 / Arfy (`fis_paper.py`) | ✗ |
| Prediksi FIS diperbaiki (256 aturan, D4–D7) | S3 / Elyne (`fis_fixed.py`) | ✗ |
| McNemar + block bootstrap per sesi | S4 / Gabby (`evaluate.py`) | ✗ |
| Skema `results_s5.csv` (D11) | §8 | spesifikasi ada |

Spesifikasi S5 sendiri sudah lengkap dan tidak bergantung pada kode orang lain **kalau** prediksi
diberikan sebagai vektor: `perturb()` (D12), `flip_rate()`, `sweep()` bisa ditulis generik atas
`predict(X) -> index`. Yang tidak bisa ditulis generik: sweep lebar transisi (`mult` 0–3) dan
sensitivitas cut point/sisi output — keduanya harus memanggil ulang FIS.

**Blocker utama: 0 dari 4 dependency ada.** S5 tidak bisa menghasilkan satu pun angka hari ini.

## 6. Deliverable S5 (checklist dari §9 + §10 + §11)

1. Flip rate kelas, mean |Δ indeks|, % lonjakan ≥ 20 poin — crisp + 3×paper + 3×fixed, 20 perturbasi (D12), seed 42; varian kedua DO seragam ±0,5.
2. Flip rate **per jarak ke ambang terdekat** (binned).
3. Sweep lebar transisi `mult` ∈ {0; 0,5; 1; 2; 3} → kesesuaian label vs flip rate vs |Δ indeks|.
4. Sensitivitas cut point (25/50/75 ± 5) & sisi output (Sugeno pada centroid Mamdani; Tsukamoto arah monoton dibalik) → apakah peringkat 3 metode berubah.
5. Defuzzify-then-threshold vs `class_argmax` — di `real_qc` dan di grid D10.
6. Output: `results/figures/s5_flip_rate.png`, `s5_trade_off_lebar.png`, `s5_sensitivitas_cut.png`, `results/results_s5.csv` (kolom D11, 18 kolom).

## 7. Ketidakcocokan Kontrak Tool vs Roadmap

Tool bawaanku (`scan_workspace`, `sanity_gate`, `save_result_row`) ter-hardcode ke spesifikasi lain:
Kelompok 8, `data/raw/synthetic_pond.csv` 5.400 baris, `clean.csv` 5.383, split `seed42.json`
3.764/1.619, skenario S0–S7, `results/results.csv` 24 kolom. Repo nyata: Kelompok 1, data asli 994,
S1–S5, `results_s{n}.csv` 18 kolom. **Keputusan: ikuti roadmap** (sesuai instruksi Aira); tool
sanity/save tidak dipakai untuk angka repo ini, verifikasi dilakukan manual + lewat `results_s5.csv`.

## 8. Usulan Urutan Kerja

1. `src/robustness.py`: D12 perturb (Gaussian σ = akurasi sensor + varian DO seragam), `flip_rate`,
   `mean_abs_delta_index`, `pct_spike_ge20`, binning jarak-ke-ambang, `sweep(mult)`. API generik
   `predict(X) -> index`.
2. Shim dependency minimal **di luar PR** (hanya agar S5 bisa jalan): D2 QC → `real_qc` 287 baris,
   D3+D4+D5 label & MF, D6/D7 inferensi 3 metode, FIS paper D8. Semua self-check terhadap target §8
   (153/554/287/0; rule base 256/256; kasus kewajaran 7/7) sebelum dipakai.
3. Jalankan 5 butir S5, tulis `results_s5.csv` per baris (per sistem × per setelan), bukan di akhir.
4. 3 PNG wajib + Restart & Run All notebook S5 → PR ke `main`, reviewer Gabby (§12).

## 9. Risiko

- Shim FIS bisa bikin duplikasi kerja Elyne/Arfy → harus jelas: **shim tidak di-PR ke main**, atau
  kalau di-PR, diserahkan ke pemilik modul sebagai referensi.
- Notebook S5 wajib lolos Restart & Run All; kalau bergantung pada shim sementara, notebook bisa
  rusak saat shim diganti modul resmi → notebook harus `import` dari `src/` saja.
- 287 baris / 6 sesi → CI block bootstrap lebar; klaim "lebih tahan noise" wajib disertai CI, bukan mean saja.
