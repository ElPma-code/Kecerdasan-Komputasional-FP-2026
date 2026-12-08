# Analisis Awal Repo — Catatan Kerja (belum masuk hasil eksperimen)

Status: **kerangka kosong**. Belum ada satu pun artefak skenario.
Ditulis sebagai memori kerja sebelum roadmap tim turun.

## 1. Inventaris

| Path | Isi | Status |
|---|---|---|
| `README.md` | 11.912 B — isi proposal lengkap §1–5 (S1–S7, metrik, hasil uji awal) | ada |
| `Source/document.pdf` | 799.165 B — paper Santi dkk., J-TIT 13(1) 2026, 10 halaman | ada |
| `data/Data Sampling Pengmas 2024_bulan 5-12 - Sheet1.csv` | 60,3 KB, 994×10 | ada |
| `src/`, `notebooks/`, `reports/`, `logs/` | — | kosong |
| `data/raw/`, `data/processed/`, `data/external/` | — | kosong |
| `results/splits/`, `preds/`, `models/`, `figures/`, `findings/` | — | kosong |

- `PROPOSAL.md` **tidak ada** → tool `read_proposal` tidak berfungsi. Substansinya ada di `README.md`.
- Kontrak file: **0 dari 8** ada.
- Git: `main` sinkron `origin/main` (ahead 0 / behind 0); commit `57c169c Upload Dataset`, `2756d94 Updated Readme and Paper`.

## 2. Paper (Source/document.pdf)

Dibaca dengan decoder manual (stream Flate + CMap ToUnicode), karena kernel tidak punya
`fitz`/`pypdf`/`pdfplumber`. Hasil: 10 halaman, 48.440 karakter teks.

Tabel 3 (Klaim utama):

| Metode | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Mamdani | 0.800 | 0.825 | 0.800 | 0.797 |
| Sugeno | 0.700 | 0.880 | 0.700 | 0.728 |
| Tsukamoto | 0.700 | 0.880 | 0.700 | 0.728 |

Tabel 1 (ambang ideal, dasar label referensi):

| Parameter | Ideal |
|---|---|
| Suhu | 28–32 °C |
| DO | **≥ 4 mg/L** |
| Salinitas | 15–30 ppt |
| pH | 7.5–8.5 |

Catatan: README memakai **DO ≥ 5**, paper memakai **DO ≥ 4** → harus diputuskan sebelum pelabelan.

Tabel 2 (rule base) — direkonstruksi dari teks urutan label:

- tepat **68 aturan**, 68 kombinasi unik, 0 duplikat
- **188 dari 256** kombinasi tidak tercakup (73,4%)
- distribusi output: Good 6 (8,8%), Medium 17, Bad 23, Very Bad 22
- pelanggaran monotonisitas: **15/68** dengan definisi "output lebih baik dari input terburuk";
  README mengklaim 4 → definisi pengukuran belum disamakan

Bukti sirkularitas (bahan S3): label referensi dibentuk dari ambang Tabel 1 (§2.3), lalu FIS
dievaluasi terhadap label tersebut. Tabel 4 hanya 15 sampel anekdotal; Tabel 3 tanpa macro/weighted.

## 3. Data Pengmas (994 baris)

- 10 kolom, **5 kolom terakhir 100% kosong** (`Unnamed: 5..8`, `' '`)
- desimal memakai **koma** → wajib `str.replace(",", ".")` sebelum `to_numeric`
- setelah parsing: 0 NaN pada 4 parameter

| Variabel | min | median | max | di luar wajar | patuh rentang "Good" |
|---|---|---|---|---|---|
| Suhu | 16,00 | 25,69 | 34,63 | 4 | 8,4% |
| Oksigen | 4 | 5 | 7 | 0 | 64,4% (≥5) |
| Salinitas | 0 | 0 | 44,35 | 0 | 6,3% |
| pH | 0,78 | 6,66 | 10,62 | 289 (di luar 6–9) | 2,3% |

- **0 dari 994** baris lolos keempat kriteria sekaligus → label worst-case akan didominasi
  Very Bad/Bad, berbeda jauh dari distribusi sintetis di README (Good 33,3%, Very Bad 6,7%).
- Sensor macet: salinitas 0 selama 614 baris, oksigen 197 baris, suhu 153 baris, pH 53 baris.
- Waktu: hanya 16 hari unik (Mei, Jun, Jul, Sep, Okt, Des 2024), median interval 1 menit,
  gap maksimum ±58 hari, 4 timestamp duplikat, tidak terurut. **Tidak ada kolom ID kolam.**
- Rentang file (Mei–Des 2024) tidak cocok dengan klaim paper (Des 2024–Apr 2025);
  judul file menyebut "Pengmas 2024" sedangkan paper §2.1 menyebut Pengmas 2025.

## 4. Konsekuensi

1. Data sintetis 5.400 (kontrak `data/raw/synthetic_pond.csv`) **belum dibuat**; simulator belum ada.
2. Angka README §5 (F1 0,282 / 0,670 / 0,908 / 1,000; GA 0,912) tidak punya artefak di repo ini
   → belum bisa diverifikasi, jangan dikutip sebagai hasil sampai direproduksi.
3. Tanpa ID kolam: block bootstrap per kolam-hari dan split per kolam butuh asumsi eksplisit.
4. Distribusi kelas data nyata timpang → macro-F1 wajib, CI block bootstrap akan lebar.

## 5. Keputusan yang menunggu Aira/tim

- Dataset mana yang jadi kontrak: sintetis 5.400, nyata 994, atau keduanya (sintetis utama +
  nyata sebagai validasi eksternal).
- Ambang DO untuk label standar: ≥ 4 (paper) atau ≥ 5 (README).
