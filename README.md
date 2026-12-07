# TUBES-IB — Tugas Besar Inteligensi Buatan (UAS 2026)

Klasifikasi **Multi-Class** dan **Binary-Class** menggunakan arsitektur **Artificial Neural Network (ANN)** dengan Python & PyTorch.

## Struktur Proyek
- `Predict Students' Dropout and Academic Success/` — Dataset **Multi-Class** (3 kelas: `Dropout`, `Enrolled`, `Graduate`)
  - `data.csv`, `ANN_Multiclass_StudentDropout.ipynb`, `ANN_Multiclass_StudentDropout.html`
- `PhiUSIIL Phishing URL Website/` — Dataset **Binary-Class** (2 kelas: `Phishing (0)`, `Legitimate (1)`)
  - `PhiUSIIL_Phishing_URL_Dataset.csv`, `ANN_Binary_PhishingURL.ipynb`, `ANN_Binary_PhishingURL.html`
- `requirements.txt` — Daftar dependensi Python

---

## 1. Kerangka Video Presentasi YouTube (Maksimal 15 Menit — 4 Orang)

### Ketentuan Wajib Video
- **Durasi maksimal:** 15 menit (target aman: **12–14 menit**).
- **Wajah semua anggota kelompok (4 orang) wajib tampil** di dalam video (misal via *camera overlay* / Zoom / OBS).
- **Judul upload YouTube:** `Presentasi Tubes AI – Semester Ganjil 26/27 - NamaKelompok`
- **4 Komponen Wajib:** (a) Pendahuluan, (b) Landasan Teori, (c) Simulasi & Hasil Eksperimen, (d) Kesimpulan.

### Pembagian Tugas & Poin Bahasan (4 Orang)

| Anggota | Bagian | Alokasi Waktu | Fokus Utama |
|---|---|---|---|
| **Anggota 1** | **Pembukaan & Bab 1: Pendahuluan (Dataset & Preprocessing)** | ± 3,5 menit | Perkenalan tim, tujuan tugas, EDA & preprocessing kedua dataset |
| **Anggota 2** | **Bab 2: Landasan Teori & Skema Eksperimen ANN** | ± 3,5 menit | Cara kerja ANN (MLP), perbedaan Multi-Class vs Binary-Class, desain eksperimen |
| **Anggota 3** | **Bab 3A: Simulasi & Hasil Eksperimen Multi-Class (Student Dropout)** | ± 3,5 menit | Demo singkat notebook, hasil training/validasi (`E1`–`E11`), hasil test & analisis `Enrolled` |
| **Anggota 4** | **Bab 3B & Bab 4: Simulasi & Hasil Binary-Class (PhiUSIIL) + Kesimpulan** | ± 3,5 menit | Demo singkat notebook, hasil training/test (`E1`–`E8`), perbandingan & kesimpulan akhir |

---

#### Detail Bahasan Anggota 1 — Pembukaan & Pendahuluan (± 3,5 menit)
1. **Pembukaan & Perkenalan Tim (30 detik):**
   - Salam, sebutkan nama kelompok dan perkenalkan 4 anggota beserta NIM.
   - Jelaskan tujuan Tugas Besar: membangun dan mengevaluasi model ANN pada **1 dataset Multi-Class** dan **1 dataset Binary-Class**.
2. **Pemahaman Dataset (EDA) — Kedua Dataset (1,5 menit):**
   - **Multi-Class (*Predict Students' Dropout and Academic Success*):** 4.424 baris, 36 fitur, 3 kelas tidak seimbang (`Graduate` ±50%, `Dropout` ±32%, `Enrolled` ±18%). Fitur penting: SKS lulus & nilai semester 1–2, status pembayaran UKT, dan beasiswa.
   - **Binary-Class (*PhiUSIIL Phishing URL Website*):** 235.795 URL, 55 fitur awal, 2 kelas relatif seimbang (`Phishing (0)` 42,81% vs `Legitimate (1)` 57,19%), 0 *missing values*. Fitur penting: `URLSimilarityIndex`, `IsHTTPS`, `HasSocialNet`, `LineOfCode`.
3. **Pemrosesan Awal Dataset / Preprocessing (1,5 menit):**
   - **Pembagian data *stratified*:** 70% Train, 15% Validation, 15% Test (menjaga proporsi kelas).
   - **Student Dropout:** *One-hot encoding* 9 fitur kategorikal (menghasilkan 127 fitur input) + `StandardScaler` untuk fitur numerik.
   - **PhiUSIIL Phishing:** Membuang 5 kolom teks/ID (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`) → menyisakan 50 fitur numerik & biner + `StandardScaler` untuk fitur numerik.
   - Tekankan prinsip penting: *encoder* & *scaler* hanya di-`fit` pada data **Train** untuk mencegah *data leakage*.

#### Detail Bahasan Anggota 2 — Landasan Teori & Skema Eksperimen (± 3,5 menit)
1. **Konsep Dasar Artificial Neural Network / MLP (1,5 menit):**
   - Struktur **Input Layer → Hidden Layer(s) → Output Layer**.
   - Alur *forward propagation* (perkalian bobot + bias + fungsi aktivasi) hingga *backpropagation* (menghitung gradien loss dan memperbarui bobot menggunakan optimizer `Adam` / `SGD momentum`).
   - Peran fungsi aktivasi (`ReLU`, `LeakyReLU`, `Tanh`) dan teknik regularisasi (`Dropout`, `BatchNorm`, `weight_decay`, serta **Early Stopping** untuk mencegah *overfitting*).
2. **Perbedaan Arsitektur Multi-Class vs Binary-Class (1 menit):**
   - **Multi-Class:** Output **3 neuron** + fungsi loss `CrossEntropyLoss` (Softmax implisit), metrik utama *Accuracy* dan *Macro F1-Score* (karena kelas *imbalanced*).
   - **Binary-Class:** Output **1 neuron** + fungsi loss `BCEWithLogitsLoss` (Sigmoid implisit), metrik utama *Accuracy, Precision, Recall, F1-Score*, dan *ROC-AUC*.
3. **Skema Eksperimen yang Dirancang (1 menit):**
   - Jelaskan strategi eksperimen bertahap dari *baseline* (1 hidden layer `32`) → menambah kedalaman `(64, 32)` & `(128, 64, 32)` → membandingkan aktivasi → menambah regularisasi → membandingkan optimizer & *learning rate* → menguji pembobotan kelas (`class_weight` pada Multi-Class & `pos_weight` pada Binary-Class).

#### Detail Bahasan Anggota 3 — Simulasi & Hasil Eksperimen Multi-Class (± 3,5 menit)
1. **Simulasi / Tampilan Notebook `ANN_Multiclass_StudentDropout.ipynb` (45 detik):**
   - Tunjukkan sekilas sel definisi kelas `ANN`, loop training dengan *early stopping*, dan proses menjalankan eksperimen `E1`–`E11` (3 *seed*: `42`, `7`, `2026`).
2. **Hasil Pelatihan & Pemilihan Model Terbaik (1,5 menit):**
   - Tampilkan tabel perbandingan `E1`–`E11` dan grafik *Train vs Validation Loss/Accuracy*.
   - Jelaskan fenomena *overfitting* di epoch awal (±6–15 epoch) dan bagaimana *early stopping* mengembalikan bobot terbaik.
   - Model terbaik berdasarkan *Validation Macro-F1*: **`E5` — 3 hidden layer `(128, 64, 32)` dengan `LeakyReLU` + `Adam (lr=0.001)`**.
3. **Hasil Pengujian Data Test & Analisis (1,25 menit):**
   - Tampilkan metrik test (`Accuracy ±0.79`, `Macro-F1 ±0.73`) dan **Confusion Matrix**.
   - Jelaskan mengapa kelas `Graduate` & `Dropout` mudah diprediksi (F1 > 0.8), sedangkan kelas `Enrolled` paling sulit (F1 ≈ 0.5), serta efek *trade-off* `class_weight` (`E10`/`E11`) yang menaikkan recall `Enrolled` hingga ±0.72–0.77.

#### Detail Bahasan Anggota 4 — Simulasi & Hasil Binary-Class + Kesimpulan (± 3,5 menit)
1. **Simulasi / Tampilan Notebook `ANN_Binary_PhishingURL.ipynb` (45 detik):**
   - Tunjukkan sekilas kelas `BinaryANN` (1 output neuron, `BCEWithLogitsLoss`), `batch_size=2048` agar ringan & cepat di CPU, serta 8 skema eksperimen (`E1`–`E8`).
2. **Hasil Pelatihan & Pengujian Data Test (1,5 menit):**
   - Tampilkan tabel perbandingan `E1`–`E8` dan kurva *Loss/Accuracy*.
   - Model terbaik berdasarkan *Validation F1*: **`E3` — 3 hidden layer `(128, 64, 32)`, `ReLU`, `Adam (lr=0.001)`** (best epoch 17, Val Acc `0.99997`, Val F1 `0.99998`, Val AUC `1.00000`).
   - Tampilkan hasil pada **Data Test (35.370 URL)**: **Accuracy `0.99989`**, **Precision `0.99980`**, **Recall `1.00000`**, **F1-score `0.99990`**, **Macro F1 `0.99988`** (hanya 4 salah prediksi dari 35.370 URL), beserta **Confusion Matrix** & **ROC Curve**.
3. **Kesimpulan Keseluruhan & Penutup (1,25 menit):**
   - Bandingkan karakteristik kedua kasus: data terstruktur dengan fitur yang sangat diskriminatif (*PhiUSIIL*) menghasilkan akurasi >99,9%, sedangkan data perilaku manusia (*Student Dropout*) memiliki kompleksitas/overlap antar kelas (`Enrolled`) sehingga membutuhkan perhatian pada *early stopping* dan *class weighting*.
   - Salam penutup.

---

## 2. Kerangka Lengkap Pembuatan Laporan Hasil Eksplorasi (PDF)

### Ketentuan Format Laporan (Slide 4)
- **Format File:** PDF (`NamaKelompok_NIM1_NIM2_NIM3_NIM4_Laporan.pdf`)
- **Font:** Times New Roman, ukuran **12**
- **Spasi:** **1.5**
- **Margin Kertas:** Top **2.5 cm**, Bottom **2.5 cm**, Left **3 cm**, Right **2.5 cm**

### Struktur Bab & Isi Laporan

#### **Bab 1. Pendahuluan**
- Pengantar singkat mengenai latar belakang penggunaan *Artificial Neural Network (ANN)* untuk menyelesaikan masalah klasifikasi *Multi-Class* dan *Binary-Class* menggunakan Python & PyTorch.
- **Subbab 1.1. Pemahaman Dataset**
  - **Dataset 1 (Multi-Class) — *Predict Students' Dropout and Academic Success*:**
    - Sumber data (UCI ML Repository, Realinho et al., 2021), jumlah sampel (4.424 mahasiswa), 36 fitur (demografi, sosial-ekonomi, akademik semester 1 & 2), dan 3 kelas target (`Graduate` ~50%, `Dropout` ~32%, `Enrolled` ~18% — *imbalanced*).
    - Lampirkan grafik distribusi kelas dan grafik korelasi fitur terhadap target.
  - **Dataset 2 (Binary-Class) — *PhiUSIIL Phishing URL Website*:**
    - Sumber data (UCI ML Repository, Prasad & Chandra, 2024), jumlah sampel (235.795 URL), 55 fitur awal (0 *missing values*), dan 2 kelas target (`Phishing (0)` 42,81% dan `Legitimate (1)` 57,19% — relatif seimbang).
    - Lampirkan grafik distribusi kelas dan top 15 fitur berkorelasi kuat (`URLSimilarityIndex`, `IsHTTPS`, `HasSocialNet`, `LineOfCode`, dll.).
- **Subbab 1.2. Pemrosesan Awal Dataset**
  - Penjelasan alur *preprocessing* pada kedua dataset:
    - Pembagian data *stratified* **70% Train / 15% Validation / 15% Test** (sertakan tabel jumlah sampel per partisi).
    - **Student Dropout:** *Label encoding* target (`0, 1, 2`), *One-Hot Encoding* untuk 9 fitur kategorikal (menjadi 127 fitur input), *passthrough* fitur biner, dan `StandardScaler` pada fitur numerik.
    - **PhiUSIIL Phishing:** Penghapusan 5 kolom teks/ID (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`) menyisakan 50 fitur numerik & biner, lalu `StandardScaler` pada fitur numerik.
    - Penjelasan pencegahan *data leakage* (*scaler* dan *encoder* hanya di-`fit` pada data Train).

#### **Bab 2. Landasan Teori**
- **Subbab 2.1. Penjelasan Metode dan Model Learning**
  - Konsep **Artificial Neural Network (ANN)** / *Multilayer Perceptron (MLP)*: neuron, bobot, bias, *forward propagation*, dan *backpropagation*.
  - Fungsi aktivasi yang digunakan (`ReLU`, `LeakyReLU`, `Tanh`).
  - Fungsi loss: `CrossEntropyLoss` (untuk *Multi-Class* dengan Softmax implisit) dan `BCEWithLogitsLoss` (untuk *Binary-Class* dengan Sigmoid implisit).
  - Optimizer (`Adam` vs `SGD` dengan momentum) dan teknik regularisasi (`Dropout`, `BatchNorm`, `weight_decay`, serta *Early Stopping*).
  - Metrik evaluasi: *Accuracy, Precision, Recall, F1-Score (Macro & Binary), ROC-AUC*, dan *Confusion Matrix*.
- **Subbab 2.2. Skema Eksperimen dalam ANN Learning**
  - Tabel daftar konfigurasi eksperimen untuk **Multi-Class (`E1`–`E11`, 3 seed, maks. 300 epoch, patience 25)** beserta tujuan tiap modifikasi (kedalaman layer, aktivasi, regularisasi, optimizer, learning rate, `class_weight`).
  - Tabel daftar konfigurasi eksperimen untuk **Binary-Class (`E1`–`E8`, `batch_size=2048`, maks. 25 epoch, patience 5)** beserta tujuan tiap modifikasi (`E1`–`E8`, termasuk `pos_weight`).

#### **Bab 3. Hasil Eksperimen dan Pembahasan**
- **Subbab 3.1. Hasil Pelatihan Model ANN**
  - **Dataset 1 (Multi-Class):**
    - Tabel perbandingan hasil validasi `E1`–`E11` (Train Acc, Val Acc ± std, Val Macro-F1 ± std, Best Epoch).
    - Grafik kurva *Training vs Validation Loss & Accuracy* model terbaik (`E5`).
    - Pembahasan: munculnya *overfitting* di epoch awal, efektivitas *early stopping*, perbandingan Adam vs SGD & learning rate, serta dampak `class_weight`.
  - **Dataset 2 (Binary-Class):**
    - Tabel perbandingan hasil validasi `E1`–`E8` (Train Acc, Val Acc, Val F1, Val AUC, Best Epoch, Waktu).
    - Grafik perbandingan performa validasi & kurva *Loss/Accuracy* model terbaik (`E3`).
    - Pembahasan: konvergensi cepat pada dataset PhiUSIIL dan kestabilan performa di seluruh variasi arsitektur.
- **Subbab 3.2. Hasil Pengujian Model ANN**
  - **Dataset 1 (Multi-Class):**
    - Metrik pengujian data test model terbaik `E5` (`Accuracy ±0.79`, `Macro-F1 ±0.73`), *classification report* per kelas, dan *Confusion Matrix*.
    - Analisis kesulitan prediksi kelas `Enrolled` dan *trade-off* model `class_weight` (`E10`/`E11`).
  - **Dataset 2 (Binary-Class):**
    - Metrik pengujian data test (35.370 URL) model terbaik `E3`: **Accuracy `0.99989`**, **Precision `0.99980`**, **Recall `1.00000`**, **F1-score `0.99990`**, **Macro F1 `0.99988`**, *classification report*, *Confusion Matrix*, dan *ROC Curve*.
    - Tabel perbandingan performa seluruh eksperimen pada data test serta contoh prediksi probabilitas sampel.

#### **Bab 4. Kesimpulan**
- Rangkuman hasil utama dari kedua eksperimen (arsitektur terbaik, metrik test akhir, peran *preprocessing* dan *early stopping*).
- Perbandingan singkat karakteristik kedua dataset (*Student Dropout* yang *imbalanced* & kompleks antar kelas vs *PhiUSIIL* yang sangat diskriminatif).
- Saran pengembangan selanjutnya (misal *hyperparameter tuning* lanjutan atau eksplorasi fitur teks URL dengan model NLP).

---

## 3. Checklist Pengumpulan E-Learning
**Batas Akhir:** Sabtu, **12 Desember 2026 pukul 23.59 WIB**
- [ ] `NamaKelompok_NIM1_NIM2_NIM3_NIM4_ModelANN.pdf` (gabungan export PDF dari kedua notebook `.ipynb`)
- [ ] `NamaKelompok_NIM1_NIM2_NIM3_NIM4_Laporan.pdf` (sesuai Bab 1–4 dan aturan format Times New Roman 12, spasi 1.5, margin 2.5/2.5/3/2.5 cm)
- [ ] Link YouTube video presentasi berjudul `Presentasi Tubes AI – Semester Ganjil 26/27 - NamaKelompok` (maks. 15 menit, semua wajah anggota tampil)
- [ ] Persiapan sesi tanya jawab saat Jadwal UAS (maks. 15 menit, semua anggota wajib hadir)
