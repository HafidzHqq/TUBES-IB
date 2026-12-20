# Materi Video Presentasi — Tubes AI (ANN)

**Judul YouTube:** `Presentasi Tubes AI – Semester Ganjil 26/27 - NamaKelompok`
**Durasi target:** ± 13 menit (batas maksimal 15 menit) · **4 pembicara** · wajah semua anggota tampil (webcam di pojok layar)

| Bagian (wajib) | Pembicara | Slide | Waktu |
|---|---|---|---|
| a. Pendahuluan | Anggota 1 | 1–5 | ± 3 menit |
| b. Landasan Teori | Anggota 2 | 6–9 | ± 3 menit |
| c. Simulasi & Hasil — Multi-class | Anggota 3 | 10–13 | ± 3,5 menit |
| c. Simulasi & Hasil — Binary + d. Kesimpulan | Anggota 4 | 14–18 | ± 3,5 menit |

> Kalau kelompok hanya 3 orang: Anggota 2 juga membawakan bagian Anggota 1 (slide 1–9), Anggota 3 dan 4 tetap.
> Ganti semua `[...]` dengan data kelompok kalian.

---

## BAGIAN A — PENDAHULUAN (Anggota 1, ± 3 menit)

### Slide 1 — Judul
**Isi slide:**
- Klasifikasi Multi-Class dan Binary-Class dengan Artificial Neural Network
- Tugas Besar Inteligensi Buatan 2026 · Kelompok [Nama]
- Nama & NIM 4 anggota · Prodi Teknik Informatika, ITERA

**Naskah:**
> Assalamualaikum warahmatullahi wabarakatuh, selamat [pagi/siang] Bapak dosen dan teman-teman. Kami dari kelompok [nama], beranggotakan saya [nama, NIM], [nama, NIM], [nama, NIM], dan [nama, NIM]. Pada video ini kami akan mempresentasikan tugas besar Inteligensi Buatan, yaitu membangun model Artificial Neural Network untuk dua kasus klasifikasi: satu multi-class dan satu binary-class.

### Slide 2 — Tujuan & Dataset yang Dipilih
**Isi slide:**
| | Multi-class | Binary-class |
|---|---|---|
| Dataset | Predict Students' Dropout and Academic Success | PhiUSIIL Phishing URL Website |
| Sumber | UCI ML Repository (Realinho dkk., 2021) | UCI ML Repository (Prasad & Chandra, 2024) |
| Tugas | Memprediksi status akhir mahasiswa | Mendeteksi URL phishing |
| Kelas | Dropout / Enrolled / Graduate | Phishing (0) / Legitimate (1) |

Tools: Python, PyTorch, scikit-learn, pandas, matplotlib

**Naskah:**
> Dari lima dataset yang disediakan, kami memilih dua. Untuk multi-class kami memakai dataset Student Dropout, yang bertujuan memprediksi apakah seorang mahasiswa akan dropout, masih terdaftar atau enrolled, atau lulus. Untuk binary-class kami memakai dataset PhiUSIIL, yaitu mendeteksi apakah sebuah URL termasuk phishing atau legitimate. Seluruh model dibangun dengan Python menggunakan library PyTorch.

### Slide 3 — Pemahaman Dataset 1: Student Dropout
**Isi slide:**
- 4.424 mahasiswa, 36 fitur, tanpa missing value & duplikat
- Fitur: demografi, sosial-ekonomi, nilai & SKS semester 1–2, makroekonomi
- Kelas **tidak seimbang**: Graduate 49,9% · Dropout 32,1% · Enrolled 17,9%
- Fitur paling berpengaruh: SKS lulus & nilai semester 1–2, status bayar UKT, beasiswa, usia saat masuk

**Visual:** grafik distribusi kelas + grafik korelasi fitur (dari notebook multi-class, bagian 2.1 & 2.3)

**Naskah:**
> Dataset pertama berisi 4.424 data mahasiswa dengan 36 fitur, tanpa missing value maupun duplikat. Yang perlu diperhatikan, kelasnya tidak seimbang: Graduate sekitar 50 persen, Dropout 32 persen, dan Enrolled hanya 18 persen. Karena itu kami tidak hanya memakai akurasi, tetapi juga macro F1-score. Dari analisis korelasi, fitur yang paling berpengaruh adalah performa akademik, yaitu jumlah SKS lulus dan nilai di semester 1 dan 2, lalu status pembayaran uang kuliah dan beasiswa.

### Slide 4 — Pemahaman Dataset 2: PhiUSIIL Phishing
**Isi slide:**
- 235.795 URL, 55 kolom atribut + 1 label, tanpa missing value & duplikat
- Fitur: struktur URL (panjang, karakter, TLD, HTTPS) & isi halaman (jumlah baris kode, link, form, sosial media)
- Kelas relatif seimbang: Legitimate 57,19% · Phishing 42,81%
- Fitur paling berpengaruh: `URLSimilarityIndex`, `IsHTTPS`, `HasSocialNet`, `LineOfCode`

**Visual:** grafik distribusi kelas + top fitur berkorelasi (notebook binary, bagian 2.1 & 2.2)

**Naskah:**
> Dataset kedua jauh lebih besar, yaitu 235 ribu URL dengan 55 atribut, juga tanpa missing value. Atributnya menggambarkan struktur URL, seperti panjang URL, penggunaan HTTPS, dan TLD, serta isi halaman web, seperti jumlah baris kode, link, dan keberadaan tautan media sosial. Kelasnya relatif seimbang, 57 persen legitimate dan 43 persen phishing.

### Slide 5 — Pemrosesan Awal Dataset
**Isi slide:**
| Langkah | Student Dropout | PhiUSIIL Phishing |
|---|---|---|
| Seleksi fitur | Semua 36 fitur dipakai | Buang 5 kolom teks/ID (FILENAME, URL, Domain, TLD, Title) |
| Encoding | One-hot 9 fitur kategorikal (kategori < 10 data digabung) | — |
| Scaling | StandardScaler fitur numerik | StandardScaler fitur numerik |
| Label | Dropout=0, Enrolled=1, Graduate=2 | Phishing=0, Legitimate=1 |
| Split stratified 70/15/15 | 3.096 / 664 / 664 | 165.056 / 35.369 / 35.370 |
| Jumlah fitur input | **127** | **50** |

Prinsip: encoder & scaler hanya di-*fit* pada data **train** → mencegah *data leakage*

**Naskah:**
> Pada tahap preprocessing, kedua dataset dibagi secara stratified menjadi 70 persen data latih, 15 persen validasi, dan 15 persen uji, sehingga proporsi kelasnya tetap sama di setiap bagian. Pada dataset Student Dropout, fitur seperti jurusan dan pekerjaan orang tua sebenarnya berupa kode kategori, jadi kami ubah dengan one-hot encoding, sehingga total menjadi 127 fitur input. Pada dataset phishing, kami membuang lima kolom teks dan ID seperti URL dan judul halaman, sehingga tersisa 50 fitur. Fitur numerik di kedua dataset distandardisasi. Yang penting, scaler dan encoder hanya dilatih pada data train agar informasi dari data uji tidak bocor ke model. Selanjutnya, [nama anggota 2] akan menjelaskan landasan teorinya.

---

## BAGIAN B — LANDASAN TEORI (Anggota 2, ± 3 menit)

### Slide 6 — Artificial Neural Network (MLP)
**Isi slide:**
- ANN terinspirasi dari jaringan saraf biologis: neuron saling terhubung lewat **bobot (w)**
- Arsitektur *Multilayer Perceptron*: **Input layer → Hidden layer(s) → Output layer**
- Satu neuron: `z = Σ wᵢxᵢ + b`, lalu `a = f(z)` (f = fungsi aktivasi)
- Fungsi aktivasi: **ReLU** `max(0, z)` · **LeakyReLU** `max(0,01z, z)` · **Tanh**

**Visual:** diagram MLP (lingkaran input → hidden → output)

**Naskah:**
> Artificial Neural Network adalah model yang meniru cara kerja jaringan saraf. Yang kami gunakan adalah Multilayer Perceptron, terdiri dari input layer, satu atau lebih hidden layer, dan output layer. Setiap neuron menghitung jumlah dari input dikali bobot ditambah bias, lalu hasilnya dimasukkan ke fungsi aktivasi. Fungsi aktivasi inilah yang membuat jaringan mampu mempelajari pola non-linear. Kami membandingkan tiga fungsi aktivasi: ReLU, LeakyReLU, dan Tanh.

### Slide 7 — Proses Pembelajaran
**Isi slide:**
1. **Forward propagation** — data mengalir dari input ke output menghasilkan prediksi
2. **Loss function** — mengukur kesalahan prediksi
3. **Backpropagation** — menghitung gradien loss terhadap setiap bobot (aturan rantai)
4. **Optimizer** — memperbarui bobot: `w ← w − η · ∂L/∂w` (Adam / SGD momentum)
- Data dilatih per **mini-batch**, diulang beberapa **epoch**

**Naskah:**
> Proses belajarnya ada empat langkah. Pertama forward propagation: data masuk dan menghasilkan prediksi. Kedua, prediksi dibandingkan dengan label asli menggunakan loss function. Ketiga backpropagation: gradien loss terhadap setiap bobot dihitung dengan aturan rantai. Keempat, optimizer memperbarui bobot ke arah yang mengurangi loss. Kami membandingkan dua optimizer, yaitu Adam yang learning rate-nya adaptif, dan SGD dengan momentum. Proses ini diulang per mini-batch selama beberapa epoch.

### Slide 8 — Multi-class vs Binary-class & Regularisasi
**Isi slide:**
| | Multi-class (Dropout) | Binary-class (Phishing) |
|---|---|---|
| Output layer | 3 neuron | 1 neuron |
| Aktivasi output | Softmax | Sigmoid |
| Loss | CrossEntropyLoss | BCEWithLogitsLoss |
| Penanganan imbalance | `class_weight` | `pos_weight` |
| Metrik utama | Accuracy, Macro F1 | Accuracy, Precision, Recall, F1, ROC-AUC |

**Mencegah overfitting:** Dropout · Batch Normalization · Weight decay (L2) · **Early stopping** (berhenti saat validation loss tidak membaik, bobot terbaik dikembalikan)

**Naskah:**
> Perbedaan utama kedua kasus ada di output layer. Untuk multi-class kami memakai tiga neuron dengan softmax, yang menghasilkan probabilitas untuk tiap kelas, dan loss cross-entropy. Untuk binary cukup satu neuron dengan sigmoid dan loss binary cross-entropy. Untuk mencegah overfitting, kami menguji dropout, batch normalization, dan weight decay. Selain itu, semua model memakai early stopping: training dihentikan ketika validation loss tidak membaik lagi, lalu bobot terbaik dikembalikan.

### Slide 9 — Skema Eksperimen
**Isi slide:** setiap eksperimen mengubah **satu faktor** dari eksperimen sebelumnya

| Kode | Faktor yang diuji | Multi-class (E1–E11) | Binary (E1–E8) |
|---|---|---|---|
| E1 | Baseline | 1 hidden (32), ReLU, Adam lr 0,001 | sama |
| E2–E3 | Kedalaman | (64,32) · (128,64,32) | sama |
| E4–E5 | Aktivasi | Tanh · LeakyReLU | sama |
| E6–E7 | Regularisasi | Dropout · Dropout+BN+WD | E6: Dropout+BN+WD |
| E8–E9 | Optimizer / LR | SGD momentum · Adam lr 0,0001 | E7: SGD momentum |
| E10–E11 | Imbalance | class weight · (256,128,64)+CW | E8: pos_weight |

Pengaturan: Multi-class → batch 64, maks 300 epoch, patience 25, **3 seed** (rata-rata ± std) · Binary → batch 2048, maks 25 epoch, patience 5, 1 seed · Model terbaik dipilih dari data **validasi**, data test hanya dipakai sekali di akhir

**Naskah:**
> Skema eksperimen kami dibuat bertahap. Kami mulai dari baseline satu hidden layer berisi 32 neuron, lalu mengubah satu faktor setiap kali: kedalaman jaringan, fungsi aktivasi, regularisasi, optimizer dan learning rate, serta pembobotan kelas. Totalnya 11 eksperimen untuk multi-class dan 8 untuk binary. Karena data validasi multi-class kecil, setiap eksperimennya dijalankan dengan tiga seed berbeda lalu dirata-rata agar hasilnya tidak kebetulan. Model terbaik dipilih berdasarkan data validasi, dan data test hanya dipakai sekali di akhir. Hasilnya akan dijelaskan oleh [nama anggota 3].

---

## BAGIAN C1 — SIMULASI & HASIL MULTI-CLASS (Anggota 3, ± 3,5 menit)

### Slide 10 — Simulasi (Demo Notebook)
**Tampilkan layar:** `ANN_Multiclass_StudentDropout.ipynb` / `.html`
1. Class `ANN` (bagian 4) — layer dibangun otomatis dari konfigurasi
2. Fungsi `train_model` — loop training + early stopping
3. Sel `EXPERIMENTS` (bagian 5) dan output training tiap eksperimen (bagian 6)

**Naskah:**
> Ini notebook untuk kasus multi-class. Di bagian ini kami mendefinisikan class ANN yang fleksibel: jumlah layer, jumlah neuron, aktivasi, dropout, dan batch norm bisa diatur dari konfigurasi. Lalu fungsi train_model berisi loop training per mini-batch, perhitungan loss validasi setiap epoch, dan early stopping. Di sini terlihat daftar 11 eksperimen, dan di bawahnya hasil training masing-masing.

### Slide 11 — Hasil Pelatihan (Validasi, rata-rata 3 seed)
**Isi slide:**
| Eksperimen | Val Acc | Val Macro-F1 | Best epoch |
|---|---|---|---|
| E1 Baseline (32) | 0,771 | 0,702 | 15 |
| E2 (64,32) | 0,769 | 0,698 | 9 |
| E3 (128,64,32) | 0,771 | 0,709 | 6 |
| E4 + Tanh | 0,772 | 0,707 | 12 |
| **E5 + LeakyReLU** | **0,773** | **0,712** | **6** |
| E6 + Dropout | 0,765 | 0,693 | 8 |
| E7 + Dropout+BN+WD | 0,768 | 0,699 | 8 |
| E8 + SGD momentum | 0,758 | 0,690 | 15 |
| E9 + lr 0,0001 | 0,762 | 0,698 | 58 |
| E10 + Class weight | 0,721 | 0,687 | 8 |
| E11 (256,128,64)+CW | 0,713 | 0,678 | 6 |

**Visual:** grafik batang perbandingan + kurva loss train vs validasi E5

**Naskah:**
> Ini hasil validasinya, rata-rata dari tiga seed. Model terbaik adalah E5: tiga hidden layer 128, 64, 32 dengan LeakyReLU dan Adam, dengan macro F1 validasi 0,712. Tapi perlu dicatat, selisih antar arsitektur kecil, sekitar 0,01, masih dalam rentang standar deviasinya. Temuan yang paling menarik ada di kurva loss: validation loss mencapai titik terendah sangat cepat, sekitar epoch 6 sampai 15, lalu naik lagi sementara training loss terus turun. Itu tanda overfitting, dan early stopping berhasil menghentikannya di titik terbaik. Karena itu dropout dan batch norm tidak memberi tambahan peningkatan. SGD sedikit lebih rendah dari Adam, dan learning rate 0,0001 butuh sekitar 58 epoch, tujuh kali lebih lama, tanpa hasil yang lebih baik.

### Slide 12 — Hasil Pengujian (Data Test, 664 mahasiswa)
**Isi slide:** Model E5 → **Accuracy 0,792 · Macro F1 0,735 · Weighted F1 0,788**
| Kelas | Precision | Recall | F1 |
|---|---|---|---|
| Dropout | 0,856 | 0,780 | 0,817 |
| Enrolled | 0,551 | 0,496 | 0,522 |
| Graduate | 0,829 | 0,906 | 0,866 |

**Visual:** confusion matrix (bagian 7 notebook)

**Naskah:**
> Pada data test berisi 664 mahasiswa yang belum pernah dilihat model, model E5 mencapai akurasi 79 persen dan macro F1 0,735. Kelas Graduate dan Dropout diprediksi dengan baik, F1-nya di atas 0,8. Tetapi kelas Enrolled paling sulit, F1-nya hanya sekitar 0,52. Dari confusion matrix terlihat banyak mahasiswa Enrolled diprediksi sebagai Graduate atau Dropout.

### Slide 13 — Analisis: Kelas Enrolled & Trade-off Class Weight
**Isi slide:**
- Enrolled = kelas paling sedikit (18%) & karakteristiknya **di antara** Dropout dan Graduate
- Class weight membuat kesalahan pada kelas minoritas lebih "mahal"

| Model (data test) | Accuracy | Macro F1 | Recall Enrolled |
|---|---|---|---|
| E5 (tanpa class weight) | 0,792 | 0,735 | 0,50 |
| E10 + class weight | 0,753 | 0,722 | **0,72** |
| E11 + class weight | 0,776 | 0,747 | **0,77** |

**Naskah:**
> Mengapa Enrolled sulit? Pertama, jumlahnya paling sedikit. Kedua, mahasiswa yang masih terdaftar memang berada di antara dua kondisi: nantinya mereka bisa lulus atau bisa juga keluar, sehingga polanya tumpang tindih. Ketika kami menambahkan class weight, recall Enrolled naik dari 0,50 menjadi 0,72 sampai 0,77, tetapi akurasi keseluruhan turun. Jadi ini trade-off. Kalau tujuannya mendeteksi mahasiswa berisiko sedini mungkin, model dengan class weight justru lebih berguna. Selanjutnya, [nama anggota 4] akan menjelaskan hasil kasus binary.

---

## BAGIAN C2 + D — HASIL BINARY & KESIMPULAN (Anggota 4, ± 3,5 menit)

### Slide 14 — Simulasi (Demo Notebook)
**Tampilkan layar:** `ANN_Binary_PhishingURL.ipynb` / `.html`
1. Class `BinaryANN` — output 1 neuron, loss `BCEWithLogitsLoss`
2. Tabel eksperimen E1–E8 (bagian 5) & output training (bagian 6)

**Naskah:**
> Ini notebook untuk kasus binary. Strukturnya mirip, bedanya output layer hanya satu neuron, dan loss-nya BCEWithLogitsLoss, yang menggabungkan sigmoid dan binary cross-entropy agar stabil secara numerik. Karena datanya besar, sekitar 165 ribu data latih, kami memakai batch size 2048 supaya training cepat di CPU, sekitar satu menit per eksperimen.

### Slide 15 — Hasil Pelatihan (Validasi, 35.369 URL)
**Isi slide:**
| Eksperimen | Val Acc | Val F1 | Val AUC | Best epoch |
|---|---|---|---|---|
| E1 Baseline (32) | 0,99977 | 0,99980 | 1,0000 | 25 |
| E2 (64,32) | 0,99989 | 0,99990 | 1,0000 | 25 |
| **E3 (128,64,32)** | **0,99997** | **0,99998** | **1,0000** | **17** |
| E4 + Tanh | 0,99994 | 0,99995 | 1,0000 | 24 |
| E5 + LeakyReLU | 0,99997 | 0,99998 | 1,0000 | 17 |
| E6 + Dropout+BN+WD | 0,99994 | 0,99995 | 1,0000 | 21 |
| E7 + SGD momentum | 0,99997 | 0,99998 | 1,0000 | 23 |
| E8 + pos_weight | 0,99997 | 0,99998 | 1,0000 | 21 |

**Naskah:**
> Hasilnya sangat berbeda dari kasus pertama. Semua eksperimen mencapai akurasi validasi di atas 99,97 persen dengan AUC 1. Model terbaik adalah E3, tiga hidden layer dengan ReLU dan Adam. Beberapa model lain, yaitu E5, E7, dan E8, mendapat nilai yang sama, sehingga perbedaan antar arsitektur di sini praktis tidak berarti. Menambah layer dari satu ke tiga hanya sedikit mempercepat konvergensi, dan loss validasi E3 adalah yang terendah.

### Slide 16 — Hasil Pengujian (Data Test, 35.370 URL)
**Isi slide:** Model E3 → **Accuracy 0,99989 · Precision 0,99980 · Recall 1,00000 · F1 0,99990 · ROC-AUC 1,0000**
- Hanya **4 kesalahan dari 35.370 URL**: 4 URL phishing lolos diprediksi legitimate
- Tidak ada URL legitimate yang salah diblokir

**Visual:** confusion matrix + ROC curve (bagian 7 notebook)

**Naskah:**
> Pada data test berisi 35.370 URL, model E3 mencapai akurasi 99,989 persen. Dari confusion matrix, hanya ada empat kesalahan, yaitu empat URL phishing yang diprediksi sebagai legitimate, dan tidak ada situs legitimate yang salah dianggap phishing. Kurva ROC-nya hampir sempurna dengan AUC 1. Performa setinggi ini terjadi karena dataset ini memang hampir terpisah sempurna. Contohnya, semua URL legitimate punya URLSimilarityIndex bernilai 100, sehingga satu aturan if-else pada fitur itu saja sudah mencapai akurasi 99,6 persen. Jadi hasil ini benar, tetapi lebih mencerminkan mudahnya dataset dibanding keunggulan arsitektur ANN.

### Slide 17 — Perbandingan Kedua Kasus
**Isi slide:**
| | Student Dropout (multi) | PhiUSIIL (binary) |
|---|---|---|
| Data | 4.424 · 3 kelas imbalanced | 235.795 · 2 kelas seimbang |
| Model terbaik | (128,64,32) LeakyReLU, Adam | (128,64,32) ReLU, Adam |
| Test accuracy | 0,792 | 0,99989 |
| Test F1 | 0,735 (macro) | 0,99990 |
| Tantangan | Kelas Enrolled tumpang tindih, cepat overfit | Fitur sangat diskriminatif → hampir sempurna |

**Naskah:**
> Kalau dibandingkan, arsitektur terbaik di kedua kasus ternyata sama, yaitu tiga hidden layer 128, 64, 32 dengan Adam. Tetapi hasilnya sangat berbeda. Itu menunjukkan bahwa performa ANN lebih ditentukan oleh kualitas dan karakteristik data dibanding kerumitan arsitekturnya. Data perilaku mahasiswa punya kelas yang tumpang tindih, sedangkan data phishing punya fitur yang sangat kuat membedakan kelas.

### Slide 18 — Kesimpulan
**Isi slide:**
1. ANN (MLP) berhasil diterapkan untuk klasifikasi multi-class (akurasi 0,79, macro F1 0,73) dan binary-class (akurasi 0,9999, F1 0,9999).
2. Preprocessing yang tepat (one-hot, standardisasi, split stratified, tanpa data leakage) adalah fondasi model.
3. Pada data kecil, **early stopping** paling berperan mencegah overfitting; dropout/BN tidak menambah performa signifikan.
4. Adam konvergen lebih cepat & lebih baik dari SGD; learning rate terlalu kecil hanya memperlambat training.
5. Class weighting adalah trade-off: menaikkan recall kelas minoritas, menurunkan akurasi total.
6. Saran: tuning hyperparameter otomatis, k-fold cross-validation, dan uji ketahanan model phishing tanpa fitur dominan.

**Naskah:**
> Sebagai kesimpulan: pertama, ANN berhasil kami terapkan pada kedua kasus, dengan akurasi 79 persen untuk multi-class dan hampir 100 persen untuk binary. Kedua, preprocessing yang benar adalah fondasinya. Ketiga, pada data berukuran kecil, early stopping adalah teknik yang paling berpengaruh mencegah overfitting. Keempat, Adam lebih unggul dibanding SGD. Kelima, class weight adalah trade-off antara recall kelas minoritas dan akurasi total. Untuk pengembangan selanjutnya, kami menyarankan tuning hyperparameter otomatis, cross-validation, dan menguji model phishing tanpa fitur yang terlalu dominan. Sekian presentasi dari kelompok [nama], terima kasih. Wassalamualaikum warahmatullahi wabarakatuh.

---

## Tips Rekaman

- **Wajah semua anggota wajib terlihat.** Cara termudah: rekam lewat Zoom/Google Meet dengan *share screen* + semua kamera aktif, atau OBS dengan webcam overlay.
- Latihan dengan stopwatch. Naskah di atas ± 12–13 menit kalau dibaca santai. Jangan sampai lewat 15 menit.
- Saat demo notebook, buka file **.html** saja (sudah berisi output, tidak perlu menjalankan ulang).
- Zoom tabel/grafik saat dijelaskan supaya terbaca di video.

---

## Persiapan Tanya Jawab (UAS)

Semua anggota sebaiknya bisa menjawab, bukan hanya pembicara bagian itu.

**1. Kenapa hasil phishing hampir 100%? Apakah tidak curiga overfitting/leakage?**
> Bukan overfitting: performa train, validasi, dan test sama tinggi, dan data test tidak pernah dipakai saat training. Scaler hanya di-fit pada data train, dan kolom teks/ID (URL, Domain, Title, FILENAME) sudah dibuang.
>
> Penyebabnya, dataset ini memang hampir terpisah sempurna. Kami sudah mengeceknya:
> - **Semua 134.850 URL legitimate punya `URLSimilarityIndex` = 100**, sedangkan hanya 786 dari 100.945 URL phishing yang bernilai 100.
> - **Satu aturan if-else saja** (`URLSimilarityIndex > 98,5` → legitimate) sudah mencapai akurasi test **99,63%**.
> - **Decision tree kedalaman 2** sudah mendapat **99,989%**, sama persis dengan ANN kami. **Logistic regression** juga 99,989%.
> - **Tanpa 5 fitur terkuat** pun, logistic regression masih mencapai **99,9%**. Fitur halaman web (jumlah link eksternal, baris kode, gambar, JS) juga sangat membedakan.
>
> Jadi angka 99,99% itu benar untuk dataset ini, tetapi tugasnya memang mudah; ANN tidak lebih unggul dari model sederhana di sini. Pada URL phishing di dunia nyata, performanya kemungkinan lebih rendah, sehingga perlu diuji dengan data dari sumber lain.

**2. Kenapa memakai macro F1, bukan akurasi saja?**
> Kelas Student Dropout tidak seimbang. Model yang selalu menebak "Graduate" sudah mendapat akurasi 50%. Macro F1 merata-ratakan F1 tiap kelas dengan bobot sama, jadi kelas kecil seperti Enrolled tetap diperhitungkan.

**3. Kenapa dibagi train/validation/test, tidak train/test saja?**
> Validasi dipakai untuk memilih model terbaik dan early stopping. Kalau memilih model berdasarkan data test, hasil test jadi terlalu optimis. Test hanya dipakai sekali di akhir.

**4. Apa itu data leakage dan bagaimana kalian mencegahnya?**
> Kebocoran informasi dari data uji ke proses training. Kami mencegahnya dengan *fit* StandardScaler dan OneHotEncoder hanya pada data train, lalu menerapkannya (transform) ke validasi dan test.

**5. Kenapa one-hot encoding, bukan langsung angka kodenya?**
> Kode seperti jurusan 9254 atau 171 tidak punya urutan bermakna. Kalau dipakai langsung, model menganggap 9254 "lebih besar" dari 171. One-hot memisahkan tiap kategori menjadi kolom 0/1.

**6. Kenapa dropout/batch norm tidak meningkatkan hasil?**
> Pada data kecil, model mulai overfit di epoch 6–15 dan early stopping sudah menghentikannya di titik terbaik. Regularisasi tambahan jadi tidak banyak berpengaruh, malah sedikit mengurangi kapasitas model.

**7. Kenapa class weight justru menurunkan akurasi?**
> Class weight memperbesar penalti kesalahan pada kelas kecil (Enrolled), sehingga model lebih sering menebak Enrolled. Recall Enrolled naik (0,50 → 0,72–0,77), tetapi sebagian prediksi itu salah untuk Graduate/Dropout, sehingga akurasi total turun.

**8. Apa beda softmax dan sigmoid?**
> Softmax mengubah beberapa output menjadi probabilitas yang totalnya 1 (untuk >2 kelas). Sigmoid mengubah satu output menjadi probabilitas 0–1 (untuk 2 kelas). Di PyTorch keduanya sudah tergabung di loss (`CrossEntropyLoss`, `BCEWithLogitsLoss`) agar stabil secara numerik.

**9. Kenapa Adam lebih baik dari SGD?**
> Adam menyesuaikan learning rate tiap parameter secara adaptif dan memakai momentum, sehingga konvergen lebih cepat tanpa banyak tuning. SGD butuh learning rate yang dipilih lebih hati-hati.

**10. Kenapa multi-class pakai 3 seed, binary hanya 1?**
> Data validasi multi-class hanya 664 sampel, jadi hasil bisa berubah karena inisialisasi acak. Kami rata-ratakan 3 seed agar perbandingannya adil. Data validasi phishing berisi 35 ribu sampel sehingga hasil 1 seed sudah stabil, dan training-nya lebih lama.

**11. Apa itu early stopping dan patience?**
> Training dihentikan jika validation loss tidak membaik selama sejumlah epoch (patience: 25 untuk multi-class, 5 untuk binary). Bobot dari epoch terbaik dikembalikan.

**12. Akurasi 79% di Student Dropout itu bagus atau tidak?**
> Sebagai pembanding, kami latih model lain dengan preprocessing dan data test yang sama (664 mahasiswa):
>
> | Model | Accuracy | Macro F1 |
> |---|---|---|
> | Selalu menebak "Graduate" | 0,499 | 0,222 |
> | Decision tree (kedalaman 5) | 0,759 | 0,667 |
> | Logistic regression | 0,789 | 0,720 |
> | Gradient boosting | 0,789 | 0,721 |
> | Random forest | 0,803 | 0,717 |
> | **ANN E5 (kami)** | **0,792** | **0,735** |
>
> ANN kami setara dengan model lain, dengan macro F1 sedikit paling tinggi. Semua model mentok di sekitar 0,76–0,80, jadi batasnya ada di data (kelas Enrolled yang tumpang tindih), bukan di modelnya. Dengan 5-fold cross-validation, logistic regression dan gradient boosting rata-rata ±0,78, jadi angka 0,79 kami sedikit beruntung dari pembagian data, dan perkiraan yang lebih realistis sekitar 0,77–0,79.

**13. Apakah model ini bisa memprediksi dropout sejak mahasiswa baru mendaftar?**
> Belum. Tanpa fitur semester 1 & 2, logistic regression turun dari 0,789 ke 0,655 (macro F1 0,72 → 0,55). Model paling berguna setelah nilai semester 1 keluar: tanpa fitur semester 2 saja akurasinya masih 0,780.

**14. Kenapa arsitektur (128, 64, 32)?**
> Itu hasil eksperimen, bukan pilihan awal. Kami mulai dari 1 layer (32) lalu menambah kedalaman. Pola mengecil (128 → 64 → 32) umum dipakai agar jaringan memadatkan informasi bertahap menuju output.
