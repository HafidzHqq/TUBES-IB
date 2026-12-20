# Full Skrip Penjelasan & Tanya Jawab (Q&A) Presentasi UAS — Tubes AI (ANN)

**Mata Kuliah:** Inteligensi Buatan — Semester Ganjil 2026/2027 (Teknik Informatika, ITERA)  
**Dosen Pengampu:** Rahman Indra Kesuma, S.Kom., M.Cs. & Andika Setiawan, S.Kom., M.Cs.  
**Anggota Kelompok:**
1. **Hafidz Haqiqi** (`124140016`)
2. **Faisal H. Sinambela** (`124140040`)
3. **Muhamad Rofik Assidiqi** (`124140010`)
4. **Stevan Immanuel Simbolon** (`124140130`)

**Pendamping Visual:** Buka file [`presentasi_animasi_lengkap.html`](file:///home/hafidz/coding/tubes%20IB/presentasi_animasi_lengkap.html) di browser saat sesi presentasi/tanya jawab. Setiap jawaban di bawah disertai kode **[Modul HTML #]** agar kalian bisa langsung menampilkan animasinya sambil menjawab pertanyaan dosen.

---

## Panduan Strategi & Etika Menjawab Saat Sesi Tanya Jawab (Maks. 15 Menit)

1. **Pola Jawab 3-Langkah (P.A.B):**
   - **Poin Inti** (jawab langsung dalam 1 kalimat: *"Benar Pak / Tidak Pak, penyebabnya adalah..."*).
   - **Alasan & Data** (sebutkan angka atau bukti nyata dari eksperimen kita).
   - **Bukti Visual** (tunjukkan langsung di modul HTML atau output notebook bila perlu).
2. **Pembagian Zona Utama (tetap semua anggota wajib paham dasar semua bagian):**
   - **Zona 1 (Dataset, EDA, Preprocessing, Data Leakage):** Anggota 1
   - **Zona 2 (Teori ANN/MLP, Aktivasi, Loss, Backprop, Optimizer, Regularisasi):** Anggota 2
   - **Zona 3 (Eksperimen Multi-Class Student Dropout, Enrolled, Class Weight, Kode PyTorch):** Anggota 3
   - **Zona 4 (Eksperimen Binary-Class PhiUSIIL, Investigasi 99,99%, Perbandingan & Kesimpulan):** Anggota 4
3. **Kalimat Penyelamat Saat Butuh Waktu Berpikir / Dibantu Teman:**
   - *"Terima kasih atas pertanyaannya Pak. Izin menjawab secara singkat terlebih dahulu..."*
   - *"Izin menambahkan dari jawaban rekan saya tadi Pak, kalau kita lihat dari sisi data/kodenya..."*
   - *"Untuk bagian detail eksperimen tersebut, izin rekan saya [Nama] membantu melengkapi angkanya Pak."*
   - Jika benar-benar tidak tahu hal di luar lingkup eksperimen: *"Mohon maaf Pak, bagian tersebut belum sempat kami uji secara langsung di eksperimen ini, namun berdasarkan teori/hasil yang kami amati..."* (jangan mengarang angka!).

---

## BAGIAN 1 — DATASET & EXPLORATORY DATA ANALYSIS (EDA)
*(Tunjukkan **Modul 1: Ringkasan & EDA** di HTML)*

### Q1.1 — Kenapa memilih dua dataset ini? Apa perbedaannya?
- **Jawaban Singkat (15 detik):** Kami memilih dua dataset dengan karakteristik kontras agar perilaku ANN terlihat jelas: *Student Dropout* untuk multi-class berukuran kecil dan tidak seimbang, serta *PhiUSIIL Phishing* untuk binary-class berukuran sangat besar dengan fitur sangat diskriminatif.
- **Skrip Lengkap (Siap Ucap):**
  > "Kami memilih dua dataset ini dari lima dataset yang disediakan karena keduanya merepresentasikan dua skenario klasifikasi yang sangat kontras, Pak. Pertama, **Predict Students' Dropout and Academic Success** (4.424 data, 36 fitur, 3 kelas) untuk kasus **multi-class** — datanya relatif kecil, tidak seimbang (*Graduate* 49,9%, *Dropout* 32,1%, *Enrolled* 17,9%), dan merupakan data perilaku manusia yang polanya sering tumpang tindih. Kedua, **PhiUSIIL Phishing URL Website** (235.795 URL, 55 atribut, 2 kelas) untuk kasus **binary-class** — datanya sangat besar, relatif seimbang (*Legitimate* 57,19% vs *Phishing* 42,81%), dan fiturnya berbasis struktur teknis URL serta halaman web. Keduanya juga bersih tanpa *missing value* maupun duplikat, sehingga kami bisa fokus menguji dampak arsitektur dan hyperparameter ANN."
- **Potensi Follow-up:** *"Fitur apa yang paling berpengaruh di masing-masing dataset?"*
  - **Jawab:** "Di *Student Dropout*, fitur paling berpengaruh adalah performa akademik: jumlah SKS lulus dan nilai rata-rata semester 1 dan 2, lalu status kelancaran pembayaran UKT (*Tuition fees up to date*), beasiswa, dan usia saat mendaftar. Di *PhiUSIIL*, fitur paling dominan adalah `URLSimilarityIndex`, diikuti `IsHTTPS`, `HasSocialNet`, `HasCopyrightInfo`, dan `LineOfCode`."

### Q1.2 — Kenapa di Student Dropout memakai Macro F1-Score, tidak cukup Accuracy saja?
- **Jawaban Singkat (15 detik):** Karena distribusi kelas Student Dropout tidak seimbang (Graduate 50%, Enrolled hanya 18%). Accuracy bisa menipu, sedangkan Macro F1 menilai ketiga kelas dengan bobot setara.
- **Skrip Lengkap (Siap Ucap):**
  > "Karena dataset Student Dropout mengalami ketidakseimbangan kelas, Pak: Graduate hampir 50%, Dropout 32%, dan Enrolled hanya 18%. Kalau kita hanya mengandalkan Accuracy, model bodoh yang selalu menebak 'Graduate' saja sudah langsung dapat akurasi 49,9%, padahal ia gagal total menebak Dropout dan Enrolled (Macro F1-nya cuma 0,222). Nah, **Macro F1-score** menghitung F1-score tiap kelas lalu merata-ratakannya dengan bobot yang sama persis (1/3 masing-masing). Jadi performa buruk pada kelas minoritas seperti Enrolled tidak bisa 'disembunyikan' oleh kelas mayoritas Graduate."
- **Demo HTML:** Klik tombol **"Simulasi Model Malas (Tebak Graduate)"** di **Modul 1** untuk memperlihatkan kontras Accuracy 49,9% vs Macro F1 22,2%.

### Q1.3 — Kenapa 5 kolom di PhiUSIIL dibuang (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`)? Bukankah URL itu penting?
- **Jawaban Singkat (15 detik):** Karena kelima kolom itu berupa string/teks mentah atau ID unik, sedangkan model MLP menerima vektor numerik, dan informasi pentingnya sudah diekstrak menjadi 50 fitur numerik/biner di dataset tersebut.
- **Skrip Lengkap (Siap Ucap):**
  > "Kelima kolom tersebut berbentuk teks mentah dan identifier, Pak. `FILENAME` jelas hanya nomor ID file, tidak bermakna untuk prediksi. Sementara `URL`, `Domain`, `TLD`, dan `Title` adalah teks dengan kardinalitas sangat tinggi — kalau dipaksa di-one-hot encoding ke MLP, dimensinya bisa meledak ratusan ribu kolom dan langsung memicu overfitting. Selain itu, dataset PhiUSIIL memang sudah menyediakan representasi numerik dari teks-teks tersebut dalam 50 fitur lainnya, seperti `URLLength`, `DomainLength`, `TLDLength`, `TLDLegitimateProb`, `URLSimilarityIndex`, dan `DomainTitleMatchScore`. Kalau suatu saat ingin memanfaatkan teks mentahnya langsung, arsitektur yang lebih cocok adalah model NLP seperti Transformer atau CNN berbasis karakter, bukan MLP tabular."

---

## BAGIAN 2 — PREPROCESSING & PENCEGAHAN DATA LEAKAGE
*(Tunjukkan **Modul 2: Pipeline Preprocessing & Data Leakage** di HTML)*

### Q2.1 — Kenapa datanya dibagi menjadi 3 (Train 70% / Validation 15% / Test 15%), tidak Train/Test saja?
- **Jawaban Singkat (15 detik):** Validation dipakai untuk memilih model terbaik dan memicu early stopping; Test harus benar-benar "disegel" sampai akhir agar evaluasi tidak bias.
- **Skrip Lengkap (Siap Ucap):**
  > "Karena kita melakukan 11 eksperimen di multi-class dan 8 eksperimen di binary-class, plus kita memakai **Early Stopping**, Pak. Jika kita hanya punya Train dan Test lalu memakai Test untuk menghentikan epoch atau memilih eksperimen terbaik dari E1 sampai E11, maka secara tidak langsung informasi dari Test sudah ikut memengaruhi keputusan kita — hasilnya menjadi terlalu optimistis (*over-optimistic*). Oleh karena itu, **Train (70%)** hanya untuk update bobot, **Validation (15%)** untuk memantau early stopping dan memilih satu model pemenang, dan **Test (15%)** benar-benar dikunci dan hanya dibuka sekali di akhir sebagai simulasi data dunia nyata."

### Q2.2 — Apa itu *Stratified Split* dan kenapa wajib dipakai di sini?
- **Skrip Lengkap (Siap Ucap):**
  > "*Stratified split* adalah teknik pemisahan data yang menjaga proporsi setiap kelas tetap identik di Train, Validation, dan Test. Ini sangat penting terutama di dataset Student Dropout yang hanya punya 4.424 data dengan kelas Enrolled cuma 18%. Kalau pakai split acak biasa, bisa saja secara kebetulan porsi Enrolled di Test lebih sedikit atau lebih banyak, sehingga evaluasinya tidak adil. Dengan `stratify=y`, proporsi Graduate/Dropout/Enrolled tetap persis **49,9% / 32,1% / 18,0%** di ketiga partisi, dan di PhiUSIIL tetap **42,81% / 57,19%**."

### Q2.3 — Apa itu *Data Leakage* dan bagaimana kalian memastikannya tidak terjadi?
- **Jawaban Singkat (15 detik):** Data leakage adalah bocornya informasi statistik data uji ke proses pelatihan. Kami mencegahnya dengan memisahkan data dulu, lalu melakukan `.fit()` scaler & encoder **hanya pada data Train**.
- **Skrip Lengkap (Siap Ucap):**
  > "*Data leakage* terjadi ketika informasi dari data validasi atau data uji ikut masuk saat pelatihan, misalnya ketika kita melakukan `StandardScaler.fit_transform()` pada seluruh dataset **sebelum** di-split. Jika dilakukan sebelum split, nilai rata-rata ($\mu$) dan standar deviasi ($\sigma$) dari data test ikut terbawa ke data train. Di kode kami, langkah pertama selalu `train_test_split` terlebih dahulu. Setelah itu, `preprocessor.fit_transform(X_train)` hanya menghitung statistik pada `X_train`, lalu untuk `X_val` dan `X_test` kami hanya memanggil `.transform()` menggunakan parameter dari train. Jadi model sama sekali buta terhadap distribusi data test."
- **Demo HTML:** Klik tombol **"Mode SALAH (Data Leakage)"** vs **"Mode BENAR (Aman)"** di **Modul 2** untuk menunjukkan perbedaannya secara visual!

### Q2.4 — Kenapa fitur kategorikal di Student Dropout memakai One-Hot Encoding, padahal di CSV isinya sudah berupa angka (misal Course = 9254, 171)?
- **Jawaban Singkat (15 detik):** Karena angka itu sekadar kode nominal tanpa urutan. Jika dibiarkan sebagai angka biasa, ANN akan mengira jurusan 9254 bernilai lebih besar daripada jurusan 171.
- **Skrip Lengkap (Siap Ucap):**
  > "Meskipun 9 kolom seperti `Course`, `Application mode`, `Marital status`, dan pekerjaan orang tua ditulis dalam bentuk angka bulat di CSV, angka-angka tersebut sebenarnya adalah **kode kategori nominal**, bukan besaran kuantitatif. Misalnya jurusan berkode `9254` tidak lebih tinggi atau 50 kali lebih besar daripada jurusan berkode `171`. Karena ANN bekerja dengan perkalian bobot $w \cdot x$, memasukkan kode mentah akan membuat model salah menangkap hubungan urutan linear. Dengan **One-Hot Encoding**, tiap kategori dipisah menjadi kolom biner 0/1 sendiri sehingga bobotnya independen. Selain itu, kami menambahkan `min_frequency=10` dan `handle_unknown='infrequent_if_exist'` supaya kategori langka yang jumlahnya di bawah 10 mahasiswa digabung ke satu kategori infrequent — ini mencegah ledakan dimensi dan menjaga total fitur input tetap rapi di **127 fitur**."

### Q2.5 — Kenapa fitur numerik perlu distandardisasi (`StandardScaler`), sedangkan fitur biner (0/1) tidak?
- **Skrip Lengkap (Siap Ucap):**
  > "Fitur numerik punya skala yang jauh berbeda, Pak. Contohnya di Student Dropout ada nilai masuk sekitar 100–200, sedangkan inflasi sekitar -0,8 sampai 3,7; di PhiUSIIL `LineOfCode` bisa puluhan ribu sementara `URLSimilarityIndex` 0–100. Jika tidak distandardisasi dengan z-score $z = (x - \mu)/\sigma$ agar berpusat di 0 dengan standar deviasi 1, fitur berskala besar akan mendominasi perhitungan gradien, membuat kontur loss menjadi lonjong ekstrem, dan memperlambat konvergensi optimizer. Sementara fitur biner sudah berada di rentang 0 dan 1, sehingga cukup di-`passthrough` agar makna biner 'ada/tidak ada' tetap terjaga dan tidak mengganggu pelatihan."

---

## BAGIAN 3 — TEORI ANN/MLP, FUNGSI AKTIVASI, LOSS & OPTIMIZER
*(Tunjukkan **Modul 3**, **Modul 4**, dan **Modul 5** di HTML)*

### Q3.1 — Jelaskan cara kerja satu neuron dan seluruh alur pelatihan ANN (Forward hingga Backprop)!
- **Skrip Lengkap (Siap Ucap):**
  > "Satu neuron bekerja dalam dua tahap, Pak. Pertama kombinasi linear: $z = \sum w_i x_i + b$, yaitu setiap input dikalikan bobotnya lalu dijumlahkan dengan bias. Kedua, hasil $z$ dimasukkan ke fungsi aktivasi non-linear $a = f(z)$.
  > Secara keseluruhan, siklus belajar ANN tiap *mini-batch* ada 4 langkah:
  > 1. **Forward Propagation:** Input mengalir dari Input Layer melewati Hidden Layers (128 → 64 → 32) hingga Output Layer menghasilkan prediksi mentah (*logit*).
  > 2. **Loss Function:** Logit dibandingkan dengan label asli untuk menghitung seberapa besar kesalahan prediksi.
  > 3. **Backpropagation:** Error dialirkan mundur dari output ke input memakai **Aturan Rantai (Chain Rule)** kalkulus untuk menghitung gradien $\frac{\partial L}{\partial w}$ bagi setiap bobot dan bias.
  > 4. **Optimizer Step:** Optimizer memperbarui bobot ke arah yang menurunkan loss, secara konsep $w_{baru} = w_{lama} - \eta \cdot \frac{\partial L}{\partial w}$.
  > Proses ini diulang untuk seluruh mini-batch dalam satu **epoch**, dan dijalankan berulang selama beberapa epoch hingga loss validasi optimal."
- **Demo HTML:** Buka **Modul 3** (geser slider bobot/bias secara live) dan **Modul 4** (klik **Play Animasi Forward → Backprop**).

### Q3.2 — Kenapa butuh fungsi aktivasi non-linear? Apa bedanya ReLU, LeakyReLU, dan Tanh?
- **Jawaban Singkat (15 detik):** Tanpa aktivasi non-linear, tumpukan hidden layer secara matematis hanya setara dengan satu regresi linear. ReLU cepat tapi bisa "mati" di nilai negatif, LeakyReLU memperbaiki itu dengan kemiringan 0,01, sedangkan Tanh memetakan ke (-1, 1) namun rawan vanishing gradient di nilai ekstrem.
- **Skrip Lengkap (Siap Ucap):**
  > "Kalau kita tidak memakai fungsi aktivasi non-linear, berapapun jumlah hidden layer yang kita tumpuk, hasil perkalian matriks linear bertingkat secara matematis tetap setara dengan satu persamaan linear saja, sehingga model tidak bisa mempelajari pola kompleks.
  > Di eksperimen kami membandingkan tiga fungsi aktivasi:
  > - **ReLU** ($\max(0, z)$): Sangat cepat dan mencegah gradien menghilang di sisi positif, tapi punya kelemahan **Dying ReLU** — kalau $z < 0$, output dan gradiennya jadi 0 sehingga neuron berhenti belajar.
  > - **LeakyReLU** ($\max(0.01z, z)$): Mengatasi Dying ReLU dengan memberi kemiringan kecil `0,01` di sisi negatif sehingga gradien tetap mengalir. Inilah yang memberi Validation Macro-F1 tertinggi (E5) pada dataset Student Dropout.
  > - **Tanh** (rentang -1 hingga 1): Output-nya terpusat di nol (*zero-centered*), tapi ketika $|z|$ besar, kurvanya mendatar sehingga gradien mendekati nol (*vanishing gradient*), membuat konvergensinya sedikit lebih lambat (di Student Dropout E4 butuh ~12 epoch dibanding E3/E5 yang hanya 6 epoch)."
- **Demo HTML:** Buka **Modul 3**, geser slider hingga $z < 0$ lalu ganti tombol ReLU → LeakyReLU → Tanh agar dosen melihat langsung titik grafik dan gradiennya!

### Q3.3 — Apa perbedaan Softmax dan Sigmoid? Kenapa di kelas `ANN` / `BinaryANN` tidak ada layer Softmax atau Sigmoid di output?
- **Jawaban Singkat (15 detik):** Softmax mengubah banyak logit menjadi distribusi probabilitas yang totalnya 1 (untuk multi-class), sedangkan Sigmoid mengubah 1 logit menjadi probabilitas 0–1 (untuk binary-class). Di PyTorch keduanya sengaja tidak ditulis di `forward()` karena sudah terintegrasi di dalam `CrossEntropyLoss` dan `BCEWithLogitsLoss` agar stabil secara numerik.
- **Skrip Lengkap (Siap Ucap):**
  > "Perbedaannya ada pada jumlah kelas, Pak. **Softmax** digunakan untuk multi-class (3 neuron di Student Dropout): ia mengubah ketiga nilai logit menjadi probabilitas positif yang jumlah ketiganya pasti sama dengan 100% ($\sum p_i = 1$). Sedangkan **Sigmoid** digunakan untuk binary-class (1 neuron di PhiUSIIL): ia memetakan satu nilai logit ke rentang 0 sampai 1 sebagai probabilitas kelas positif (`Legitimate`), dengan ambang batas 0,5.
  > Nah, kenapa di method `forward()` PyTorch kami tidak menaruh `nn.Softmax()` atau `nn.Sigmoid()` di lapisan terakhir? Karena fungsi loss yang kami pakai adalah `nn.CrossEntropyLoss` (yang di dalamnya sudah menggabungkan `LogSoftmax + NLLLoss`) dan `nn.BCEWithLogitsLoss` (yang menggabungkan `Sigmoid + BCELoss`). Menggunakan *log-sum-exp trick* di dalam fungsi loss secara matematis jauh lebih **stabil secara numerik** — menghindari *overflow* atau *underflow* saat menghitung logaritma angka mendekati 0. Baru saat inferensi/prediksi (`predict()`), kami terapkan `torch.softmax()` atau `torch.sigmoid()` untuk membaca probabilitasnya."

### Q3.4 — Kenapa Adam lebih bagus/cepat dibanding SGD Momentum di eksperimen kalian? Dan apa efek Learning Rate terlalu kecil (E9)?
- **Jawaban Singkat (15 detik):** Adam secara otomatis menyesuaikan learning rate untuk tiap parameter menggunakan rata-rata gradien pertama (momentum) dan kedua (variansi), sehingga cepat konvergen tanpa tuning rumit. Sedangkan lr 0,0001 terlalu kecil sehingga butuh 58 epoch (~7x lebih lama).
- **Skrip Lengkap (Siap Ucap):**
  > "**SGD dengan Momentum** menggunakan satu nilai *learning rate* global yang sama untuk semua bobot, sehingga cukup sensitif terhadap pemilihan learning rate dan skala fitur — di Student Dropout (E8), akurasi validasinya turun ke `0,758` dan butuh 15 epoch. Sebaliknya, **Adam (Adaptive Moment Estimation)** menggabungkan konsep momentum dan skala gradien adaptif per parameter: fitur yang jarang muncul (seperti hasil one-hot encoding di Student Dropout) otomatis mendapat langkah lebih besar, sementara fitur yang gradiennya besar direm agar tidak osilasi.
  > Lalu pada eksperimen **E9**, saat learning rate Adam kita perkecil 10 kali lipat dari `0,001` menjadi `0,0001`, langkah pembaruan bobot jadi terlalu kecil sehingga butuh **58 epoch** (hampir 7–10 kali lebih lama dari E5/E7) dan hasilnya tetap tidak lebih tinggi (`val F1 0,698`)."
- **Demo HTML:** Buka **Modul 5: Arena Balap Optimizer** dan klik **Mulai Balapan** untuk memperagakan lintasan Adam vs SGD Momentum vs Adam lr 1e-4 secara live!

### Q3.5 — Kenapa arsitektur terbaiknya `(128, 64, 32)`? Kenapa polanya mengecil seperti corong?
- **Skrip Lengkap (Siap Ucap):**
  > "Arsitektur `(128, 64, 32)` bukan tebakan acak di awal, melainkan hasil eksperimen bertahap dari baseline 1 hidden layer `(32)` → 2 hidden layer `(64, 32)` → 3 hidden layer `(128, 64, 32)` → hingga kita coba perbesar lagi `(256, 128, 64)` di E11. Pola mengecil (*funnel/pyramid shape*) umum dipakai di MLP agar layer awal memiliki kapasitas cukup lebar untuk mengekstrak berbagai kombinasi fitur input, lalu layer berikutnya secara bertahap memampatkan representasi menjadi fitur yang makin abstrak dan relevan menuju jumlah neuron output (3 atau 1). Saat kita perbesar lagi ke `(256, 128, 64)`, kapasitasnya malah berlebihan untuk 3.096 data latih sehingga makin cepat overfit."

---

## BAGIAN 4 — REGULARISASI, OVERFITTING & PELATIHAN
*(Tunjukkan **Modul 6: Overfitting, Regularisasi & Early Stopping** di HTML)*

### Q4.1 — Jelaskan mekanisme Early Stopping dan arti `patience`! Apakah bobot yang dipakai itu bobot di epoch terakhir saat berhenti?
- **Jawaban Singkat (15 detik):** Bukan bobot terakhir! Early stopping memantau `val_loss`; jika tidak membaik selama `patience` epoch berturut-turut, training berhenti dan bobot dari **epoch terbaik** dikembalikan (`load_state_dict`).
- **Skrip Lengkap (Siap Ucap):**
  > "Ini poin penting Pak: bobot yang dipakai **bukan** bobot pada epoch saat training berhenti, melainkan bobot dari **epoch terbaik**. Di kode `train_model`, setiap kali `val_loss` lebih kecil dari `best_loss - 1e-4`, kami langsung menyimpan salinan bobot model memakai `copy.deepcopy(model.state_dict())` dan mereset counter `wait = 0`. Jika `val_loss` tidak membaik selama `patience` epoch berturut-turut — 25 epoch untuk Student Dropout dan 5 epoch untuk PhiUSIIL — loop dihentikan dan di akhir fungsi kami memanggil `model.load_state_dict(best_state)`. Contohnya di E5 Student Dropout, training mungkin berhenti sekitar epoch 31, tapi bobot yang dikembalikan adalah bobot terbaik di **epoch ke-6** sebelum model mulai overfitting."
- **Demo HTML:** Buka **Modul 6**, jalankan animasi kurva **Train vs Val Loss** untuk melihat titik minimum di Epoch 6, zona merah overfitting, hitungan patience, dan tombol rewind bobot terbaik!

### Q4.2 — Kenapa di Student Dropout, penambahan Dropout (E6) dan Dropout + BatchNorm + Weight Decay (E7) malah sedikit menurunkan skor dibanding E5?
- **Jawaban Singkat (15 detik):** Karena pada dataset kecil ini, Early Stopping sudah menghentikan pelatihan sangat cepat (epoch 6–8) tepat sebelum overfitting parah terjadi, sehingga penambahan Dropout 30% justru sedikit menahan kapasitas belajar model.
- **Skrip Lengkap (Siap Ucap):**
  > "Di dataset Student Dropout yang hanya punya 3.096 sampel latih, model mulai mencapai titik optimal validasi sangat cepat, yaitu di epoch 6 sampai 15. Karena **Early Stopping** sudah berfungsi sangat efektif sebagai regularisasi implisit dengan menghentikan training tepat di titik terendah validation loss, penambahan **Dropout 0,3** (yang mematikan 30% neuron acak tiap batch) justru sedikit mengurangi kapasitas efektif jaringan dalam waktu 6–8 epoch tersebut — sehingga Val Macro-F1 turun tipis dari `0,712` (E5) menjadi `0,693` (E6) dan `0,699` (E7). Perlu dicatat juga bahwa selisihnya hanya sekitar `0,01`, relatif kecil dan masih dekat dengan rentang standar deviasi antar-seed. Meskipun begitu, BatchNorm + Weight Decay di E7 terbukti membuat variansi antar-seed paling stabil (`val acc std ±0,0023`)."

### Q4.3 — Apa fungsi masing-masing Dropout, Batch Normalization, dan Weight Decay (L2)? Dan kenapa urutannya `Linear → BatchNorm → Aktivasi → Dropout`?
- **Skrip Lengkap (Siap Ucap):**
  > "- **Dropout (p=0,3):** Mematikan 30% neuron secara acak saat fase `model.train()` agar neuron tidak saling ketergantungan (*co-adaptation*). Saat `model.eval()`, Dropout otomatis dimatikan sehingga seluruh neuron aktif.
  > - **Batch Normalization (`BatchNorm1d`):** Menormalkan distribusi nilai keluaran linear tiap mini-batch agar memiliki rata-rata 0 dan variansi 1 (lalu diskalakan dengan parameter belajar $\gamma, \beta$). Ini menstabilkan gradien dan mempercepat pelatihan.
  > - **Weight Decay (`1e-4`):** Regularisasi L2 yang menambahkan penalti $\lambda \sum w^2$ ke loss agar nilai bobot tidak membengkak terlalu besar.
  > Urutan `Linear → BatchNorm → Aktivasi → Dropout` adalah praktik standar agar nilai pra-aktivasi $z$ dinormalkan dulu sebelum masuk fungsi aktivasi (menghindari saturasi di Tanh atau dying neuron di ReLU), baru kemudian hasil aktivasinya di-dropout."

### Q4.4 — Kenapa Multi-Class pakai 3 random seed (`42, 7, 2026`) dan `batch_size=64`, sedangkan Binary-Class cuma 1 seed (`42`) dan `batch_size=2048`?
- **Skrip Lengkap (Siap Ucap):**
  > "Ada dua alasan praktis dan statistik, Pak. Pertama, ukuran data validasi Student Dropout hanya **664 mahasiswa**, sehingga perubahan kecil pada inisialisasi bobot acak atau pengacakan mini-batch bisa mengubah akurasi sekitar ±0,5%–1%. Maka kami jalankan 3 seed berbeda (`42, 7, 2026`) lalu mengambil rata-rata ± standar deviasi agar pemilihan model terbaik adil dan tidak sekadar 'kebetulan hoki' di satu seed.
  > Sebaliknya, data validasi PhiUSIIL berjumlah **35.369 URL** (53 kali lebih besar), sehingga hasilnya sudah sangat stabil walau 1 seed. Selain itu, karena data latihnya 165.056 baris dan kami melatih di CPU, `batch_size=2048` mempercepat operasi matriks vektorisasi sehingga 1 eksperimen hanya butuh ~60–90 detik (sekitar 81 batch per epoch), sementara di Student Dropout `batch_size=64` menghasilkan 49 batch per epoch agar update bobot cukup sering."

---

## BAGIAN 5 — HASIL & ANALISIS MULTI-CLASS (STUDENT DROPOUT)
*(Tunjukkan **Modul 7: Eksperimen & Hasil Multi-Class** di HTML)*

### Q5.1 — [PERTANYAAN JEBAKAN!] Di tabel Data Test, E4 (`Tanh`) akurasinya `0,816` dan Macro-F1 `0,753`, lebih tinggi dari E5 (`0,792` / `0,735`). Kenapa bukan E4 yang dipilih jadi model terbaik?!
- **Jawaban Singkat (15 detik):** Karena pemilihan model **harus** dilakukan berdasarkan data **Validasi**, bukan data Test! Di data Validasi (rata-rata 3 seed), E5 tertinggi (`0,7118` vs E4 `0,7068`). Memilih E4 setelah mengintip data Test itu pelanggaran metodologi (*test set leakage*).
- **Skrip Lengkap (Siap Ucap):**
  > "Pertanyaan yang sangat tajam Pak, dan ini justru menunjukkan disiplin metodologi kami. Secara prinsip *machine learning*, pemilihan model terbaik **wajib** diputuskan hanya berdasarkan performa **Validation Set** sebelum menyentuh Test Set. Pada rata-rata 3 seed Validation Set, **E5 (LeakyReLU)** memperoleh Validation Macro-F1 tertinggi yaitu **`0,7118`** (dengan standar deviasi sangat stabil `±0,0039`), mengungguli E4 (`0,7068`).
  > Tabel evaluasi semua eksperimen di data test (bagian 7.1) kami tampilkan murni sebagai analisis retrospektif untuk melihat konsistensi model. Jika kami mengganti keputusan memilih E4 *setelah* melihat hasil data test, itu sama saja dengan melakukan *selection bias* atau membocorkan data test ke tahap pemilihan model. Lagi pula, pada 664 data uji, selisih 0,792 dan 0,816 hanya sekitar 16 mahasiswa, masih dalam fluktuasi sampling."
- **Demo HTML:** Buka **Modul 7** dan klik toggle **Validasi (Dasar Pemilihan)** vs **Data Test (Evaluasi Akhir)** untuk menjelaskan poin ini dengan elegan!

### Q5.2 — Kenapa kelas `Enrolled` paling sulit diprediksi (F1 hanya `0,522`), jauh di bawah `Graduate` (`0,866`) dan `Dropout` (`0,817`)?
- **Skrip Lengkap (Siap Ucap):**
  > "Ada dua faktor utama, Pak:
  > 1. **Faktor Distribusi Data:** `Enrolled` adalah kelas minoritas terkecil, hanya 17,95% dari dataset (794 mahasiswa total, 119 di data test), sehingga model melihat jauh lebih sedikit contoh polanya dibanding Graduate (50%) dan Dropout (32%).
  > 2. **Faktor Karakteristik Domain (Overlap):** Mahasiswa yang berstatus *Enrolled* adalah mahasiswa yang **masih aktif kuliah** saat data diambil — artinya di masa depan sebagian dari mereka akan lulus (*Graduate*) dan sebagian lagi bisa putus kuliah (*Dropout*). Nilai dan SKS mereka berada tepat di zona transisi di antara kedua kelas ekstrem tersebut. Terbukti di Confusion Matrix E5: dari **119 mahasiswa Enrolled**, hanya **59** yang tertebak Enrolled, sementara **41 orang (34%)** diprediksi Graduate dan **19 orang (16%)** diprediksi Dropout."
- **Demo HTML:** Tunjukkan **Confusion Matrix Interaktif** & **Ilustrasi Zona Tumpang Tindih Enrolled** di **Modul 7**.

### Q5.3 — Bagaimana cara kerja `class_weight` di E10 & E11, dan kenapa akurasi totalnya malah turun?
- **Jawaban Singkat (15 detik):** `class_weight` memberi bobot penalti lebih besar pada kesalahan kelas minoritas (`Enrolled = 1,856` vs `Graduate = 0,668`). Akibatnya Recall `Enrolled` melonjak dari `0,50` ke `0,72–0,77`, tapi ada trade-off berupa turunnya akurasi total.
- **Skrip Lengkap (Siap Ucap):**
  > "Bobot kelas dihitung dengan rumus seimbang (*balanced*) $w_c = \frac{N}{K \times N_c}$, menghasilkan bobot **`Enrolled = 1,856`**, **`Dropout = 1,038`**, dan **`Graduate = 0,668`**. Bobot ini dimasukkan ke `nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)`. Artinya, setiap kali model salah menebak mahasiswa Enrolled, hukumannya hampir **3 kali lebih mahal** dibanding salah menebak Graduate.
  > Hasilnya terlihat jelas sebagai *trade-off*: pada **E10**, Recall `Enrolled` melesat dari **49,6%** menjadi **72,3%**, dan pada **E11** mencapai **77,3%** (bahkan Test Macro-F1 E11 naik ke `0,747`). Namun, karena model menjadi lebih agresif menebak Enrolled, sebagian mahasiswa Graduate/Dropout ikut tertebak Enrolled sehingga Accuracy total turun dari `79,2%` ke `75,3%` (E10) atau `77,6%` (E11). Pilihan mana yang lebih baik tergantung kebutuhan kampus: kalau tujuannya sistem peringatan dini (*early warning*) untuk mendampingi mahasiswa yang belum lulus, model dengan `class_weight` justru lebih bermanfaat."
- **Demo HTML:** Geser/klik pembanding **E5 vs E10 vs E11** di **Modul 7** untuk melihat lonjakan Recall Enrolled secara animatif!

### Q5.4 — Apakah akurasi 79,2% di Student Dropout itu sudah bagus atau model ANN kalian kurang optimal?
- **Skrip Lengkap (Siap Ucap):**
  > "Untuk menjawab apakah 79,2% itu sudah optimal, kami tidak hanya menebak, tapi membandingkan ANN E5 dengan 5 model pembanding pada pembagian data dan preprocessing yang sama persis:
  > - Model baseline tebak mayoritas ('Graduate'): Acc `49,9%`, Macro F1 `0,222`
  > - Decision Tree (depth 5): Acc `75,9%`, Macro F1 `0,667`
  > - Logistic Regression: Acc `78,9%`, Macro F1 `0,720`
  > - Gradient Boosting: Acc `78,9%`, Macro F1 `0,721`
  > - Random Forest: Acc `80,3%`, Macro F1 `0,717`
  > - **ANN E5 (kami): Acc `79,2%`, Macro F1 `0,735`** (Macro F1 tertinggi!).
  > Jadi batas performa sekitar 78–80% itu memang merupakan **batas informasi (Bayes ceiling) dari datanya** karena tumpang tindih kelas Enrolled, bukan karena ANN kami kurang optimal."

### Q5.5 — Apakah model ini bisa dipakai kampus untuk memprediksi mahasiswa baru (Maba) saat baru mendaftar?
- **Skrip Lengkap (Siap Ucap):**
  > "Jujur saja, **belum optimal** jika dipakai saat baru mendaftar (sebelum masuk semester 1), Pak. Kami sempat menguji skenario *ablation* tanpa fitur nilai/SKS semester 1 & 2: akurasi pembanding turun drastis dari `78,9%` menjadi `65,5%` (Macro F1 dari `0,72` ke `0,55`), karena fitur pembeda terkuat memang ada di performa akademik kuliah. Namun, jika hanya menghapus fitur semester 2 (jadi baru melihat hasil **semester 1** saja), akurasinya masih sangat tinggi yaitu sekitar `78,0%`. Jadi skenario penerapan paling realistis adalah sebagai sistem deteksi dini **tepat setelah nilai semester 1 keluar**."

---

## BAGIAN 6 — HASIL & ANALISIS BINARY-CLASS (PHIUSIIL PHISHING)
*(Tunjukkan **Modul 8: Eksperimen & Hasil Binary-Class + Detektif 99,99%** di HTML)*

### Q6.1 — [PERTANYAAN PASTI KELUAR!] Akurasi Phishing mencapai 99,989% dan ROC-AUC 1,00000. Apakah kalian tidak curiga terjadi overfitting atau data leakage?!
- **Jawaban Singkat (15 detik):** Kami juga awalnya curiga, lalu kami investigasi! Terbukti **bukan** overfitting dan **bukan** data leakage; penyebabnya dataset PhiUSIIL memang sangat mudah dipisahkan secara alami — bahkan satu aturan `if URLSimilarityIndex > 98.5` saja sudah menghasilkan akurasi `99,63%`.
- **Skrip Lengkap (Siap Ucap):**
  > "Betul Pak, saat pertama kali melihat angka `99,989%` dan AUC `1,0000`, kami justru langsung curiga dan melakukan audit menyeluruh!
  > Pertama, **bukan overfitting** karena performa Train, Validation (`99,997%`), dan Test (`99,989%`) sama tingginya, dan kurva loss validasi terus turun rapi mengikuti train loss.
  > Kedua, **bukan data leakage** karena split stratified dilakukan di paling awal, `StandardScaler` hanya di-`fit` pada 165.056 data train, dan 5 kolom teks/ID sudah dibuang sebelum pemodelan.
  > Lalu apa penyebabnya? Setelah kami analisis fitur-fiturnya, dataset PhiUSIIL ini memang memiliki keterpisahan kelas yang nyaris sempurna:
  > 1. **100% URL Legitimate (seluruh 134.850 data)** memiliki `URLSimilarityIndex = 100`, sedangkan pada Phishing hanya 786 dari 100.945 data yang bernilai 100.
  > 2. Satu aturan sederhana `if URLSimilarityIndex > 98.5` saja sudah mencapai akurasi test **`99,63%`**.
  > 3. **Decision Tree kedalaman 2** dan **Logistic Regression** sama-sama mendapat **`99,989%`**, identik dengan ANN kami! Bahkan jika 5 fitur terkuat dibuang sekalipun, Logistic Regression masih di **`99,9%`** karena fitur struktur HTML (jumlah link eksternal, baris kode, JS, gambar) juga sangat diskriminatif.
  > Jadi kesimpulan jujur kami: angka `99,989%` itu **valid secara teknis pada dataset ini**, tapi lebih mencerminkan karakteristik dataset PhiUSIIL yang sangat bersih dan terpisah, bukan berarti ANN jauh lebih sakti daripada model sederhana. Di dunia nyata dengan URL phishing baru dari sumber lain, performanya pasti akan lebih menantang."
- **Demo HTML:** Buka **Modul 8 — Panel "Detektif 99,99%"** dan gerakkan slider threshold `URLSimilarityIndex` untuk membuktikan argumen ini langsung di depan dosen!

### Q6.2 — Di PhiUSIIL ada 4 kesalahan dari 35.370 URL. Kesalahan jenis apa itu (False Positive atau False Negative), dan seberapa berbahaya?
- **Skrip Lengkap (Siap Ucap):**
  > "Dari 35.370 URL di data test (`15.142` Phishing label 0 dan `20.228` Legitimate label 1), model E3 memprediksi dengan benar `15.138` Phishing dan seluruh `20.228` Legitimate (**0 situs asli yang salah diblokir**).
  > Keempat kesalahan tersebut semuanya adalah **URL Phishing (label 0) yang lolos diprediksi sebagai Legitimate (label 1)**. Karena di dataset ini `Legitimate = 1` adalah kelas positif, secara statistik 4 error ini adalah **4 False Positive** (sehingga Precision Legitimate = `20.228 / 20.232 = 0,99980` dan Recall Legitimate = `1,00000`). Namun dari sudut pandang **keamanan siber**, 4 URL ini adalah *missed phishing* (phishing yang lolos filter) — dan ini tetap merupakan jenis kesalahan yang paling kritis karena pengguna bisa tertipu mengklik tautan berbahaya. Jika diterapkan di produksi, kita bisa menaikkan ambang batas probabilitas Legitimate dari `0,5` misalnya menjadi `0,8` agar lebih ketat menyaring phishing."

### Q6.3 — Kenapa E3 dipilih di Binary-Class padahal E5, E7, E8 punya Val Acc dan Val F1 sama persis (`0,99997` / `0,99998`)?
- **Skrip Lengkap (Siap Ucap):**
  > "Benar Pak, E3, E5 (LeakyReLU), E7 (SGD Momentum), dan E8 (`pos_weight`) semuanya seri di Validation Accuracy `0,99997` dan Validation F1 `0,99998` (selisihnya cuma 1 URL dari 35.369 URL!). Kami memilih **E3 `(128, 64, 32)` dengan ReLU dan Adam** berdasarkan prinsip **Occam's Razor (kesederhanaan) dan efisiensi komputasi**: E3 mencapai titik optimal paling cepat yaitu di **epoch 17** dengan waktu latih tercepat (**59,4 detik**, dibanding E7/E8 yang ~89 detik karena tambahan overhead BatchNorm/Dropout), tanpa perlu regularisasi tambahan yang tidak menaikkan skor."

### Q6.4 — Apa arti `pos_weight = 0.7486` pada eksperimen E8 di Binary-Class? Kenapa nilainya kurang dari 1?
- **Skrip Lengkap (Siap Ucap):**
  > "Di PyTorch `BCEWithLogitsLoss`, parameter `pos_weight` memberi bobot pada kelas positif (`label = 1`) dengan rumus `jumlah kelas negatif / jumlah kelas positif`. Karena di dataset PhiUSIIL kelas negatif (`Phishing = 0`) jumlahnya lebih sedikit (`100.945`, 42,81%) dibanding kelas positif (`Legitimate = 1`, `134.850`, 57,19%), maka rasionya adalah `100.945 / 134.850 = 0,7486` (kurang dari 1). Tujuannya menurunkan sedikit bobot kelas mayoritas Legitimate agar proporsi penalti Phishing dan Legitimate benar-benar 50:50. Hasilnya pada E8 tetap mencapai `0,99997` di validasi (dan `0,99992` di test) karena datasetnya memang sudah sangat seimbang sejak awal."

### Q6.5 — Apa arti ROC-AUC = `1,00000`?
- **Skrip Lengkap (Siap Ucap):**
  > "**ROC Curve** memplot *True Positive Rate* (Recall) melawan *False Positive Rate* pada berbagai variasi ambang batas (*threshold*) probabilitas dari 0 hingga 1. **AUC (Area Under Curve)** mengukur luas di bawah kurva tersebut, dengan rentang `0,5` (tebakan acak) sampai `1,0` (pemisahan sempurna). Nilai `1,00000` (dibulatkan 5 desimal) berarti hampir untuk setiap pasangan acak 1 URL Legitimate dan 1 URL Phishing, model selalu memberi skor probabilitas yang lebih tinggi pada URL Legitimate."

---

## BAGIAN 7 — PERTANYAAN TEKNIS KODE PYTORCH
*(Siapkan notebook `.html` / kode sebagai referensi)*

### Q7.1 — Di loop training PyTorch, kenapa harus ada `opt.zero_grad()` sebelum `loss.backward()`?
- **Skrip Lengkap (Siap Ucap):**
  > "Secara default di PyTorch, gradien yang dihitung oleh `loss.backward()` akan **diakumulasi (dijumlahkan)** ke gradien dari iterasi mini-batch sebelumnya, bukan ditimpa. Jadi kalau kita lupa memanggil `opt.zero_grad()`, gradien dari batch 1, batch 2, dan seterusnya akan terus menumpuk sehingga arah update bobot menjadi kacau. Makanya setiap awal iterasi mini-batch, gradien harus di-nol-kan dulu."

### Q7.2 — Apa beda `model.train()` dan `model.eval()`, dan kenapa saat validasi/test dibungkus `with torch.no_grad():`?
- **Skrip Lengkap (Siap Ucap):**
  > "`model.train()` dan `model.eval()` mengubah perilaku layer yang berbeda antara training dan inferensi, khususnya **Dropout** dan **BatchNorm**:
  > - Saat `model.train()`: Dropout aktif mematikan neuron acak, dan BatchNorm menghitung rata-rata/variansi dari mini-batch saat ini.
  > - Saat `model.eval()`: Dropout dimatikan total, dan BatchNorm menggunakan statistik berjalan (*running mean/var*) yang sudah dipelajari selama training agar prediksi deterministik.
  > Sementara `with torch.no_grad():` mematikan perekaman grafik komputasi *autograd* PyTorch karena saat validasi/test kita tidak perlu backpropagation — hasilnya jauh lebih hemat RAM dan jauh lebih cepat."

### Q7.3 — Kenapa di `train_model` pakai `copy.deepcopy(model.state_dict())`, tidak langsung `best_state = model.state_dict()`?
- **Skrip Lengkap (Siap Ucap):**
  > "Karena `model.state_dict()` di PyTorch mengembalikan dictionary yang berisi **referensi (pointer)** langsung ke tensor bobot model yang sedang aktif, Pak. Kalau tidak di-`deepcopy`, saat epoch berikutnya memperbarui bobot model, isi `best_state` akan ikut berubah tertimpa! Dengan `copy.deepcopy()`, kita benar-benar menyimpan salinan *snapshot* bobot di memori pada epoch terbaik tersebut."

### Q7.4 — Kenapa memakai `DataLoader(..., shuffle=True)` di training, tapi tidak di validasi/test?
- **Skrip Lengkap (Siap Ucap):**
  > "Saat training, pengacakan (`shuffle=True`) di tiap epoch mencegah model menghafal urutan data dan memastikan setiap mini-batch mewakili distribusi seluruh kelas sehingga gradien lebih stabil. Sedangkan saat validasi dan test kita tidak memperbarui bobot, jadi urutan evaluasi tidak memengaruhi hasil metrik, dan tidak mengacak memudahkan kita mencocokkan prediksi dengan label aslinya."

---

## BAGIAN 8 — KESIMPULAN, KETERBATASAN & PENGEMBANGAN LANJUTAN
*(Tunjukkan **Modul 9: Perbandingan Akhir & Kesimpulan** di HTML)*

### Q8.1 — Apa pelajaran terbesar (takeaway) dari membandingkan kedua eksperimen ini?
- **Skrip Lengkap (Siap Ucap):**
  > "Temuan paling menarik bagi kami adalah: **arsitektur pemenang di kedua dataset ternyata identik**, yaitu 3 hidden layer `(128, 64, 32)` dengan optimizer `Adam (lr=0,001)`, tetapi hasil akhirnya sangat berbeda — `79,2%` di Student Dropout dan `99,989%` di PhiUSIIL. Ini membuktikan prinsip penting di *machine learning* bahwa **kualitas, keterpisahan fitur, dan karakteristik data jauh lebih menentukan batas performa daripada sekadar memperumit arsitektur jaringan**. Selain itu, preprocessing yang bersih bebas data leakage dan early stopping adalah kunci utama kesuksesan model."

### Q8.2 — Jika kalian punya waktu lebih, perbaikan apa yang akan dilakukan selanjutnya?
- **Skrip Lengkap (Siap Ucap):**
  > "Ada tiga pengembangan konkret yang kami rekomendasikan di laporan:
  > 1. **Stratified K-Fold Cross-Validation (misal 5-fold)** untuk Student Dropout agar estimasi akurasi tidak bergantung pada satu kali split 664 data uji (estimasi realistis 5-fold berada di kisaran 77%–79%).
  > 2. **Optimasi Hyperparameter Otomatis** menggunakan Optuna atau Bayesian Optimization, sekaligus tuning *decision threshold* pada probabilitas output untuk mengatur keseimbangan Precision dan Recall.
  > 3. **Ablation Study & Cross-Dataset Testing pada Phishing:** Menguji model PhiUSIIL terhadap URL phishing baru dari sumber eksternal (seperti PhishTank/OpenPhish) serta melatih model tanpa fitur dominan `URLSimilarityIndex`, atau mengombinasikan fitur teks URL mentah menggunakan arsitektur NLP/Character-CNN."

---

## Ringkasan Cepat Angka Penting (Wajib Hafal Semua Anggota!)

| Item | Multi-Class (Student Dropout) | Binary-Class (PhiUSIIL Phishing) |
|---|---|---|
| **Total Data** | `4.424` mahasiswa (0 missing, 0 duplikat) | `235.795` URL (0 missing, 0 duplikat) |
| **Split 70 / 15 / 15** | `3.096` / `664` / `664` (stratified) | `165.056` / `35.369` / `35.370` (stratified) |
| **Fitur Awal → Input ANN** | `36` → **`127`** (OHE 9 kat + Scaler 19 num + 8 bin) | `55` → **`50`** (Drop 5 teks/ID + Scaler 31 num + 19 bin) |
| **Distribusi Kelas** | Graduate `49,93%`, Dropout `32,12%`, Enrolled `17,95%` | Legitimate (1) `57,19%`, Phishing (0) `42,81%` |
| **Pengaturan Training** | Batch `64`, Maks `300` ep, Patience `25`, **3 seed** | Batch `2048`, Maks `25` ep, Patience `5`, **1 seed** |
| **Model Terbaik (Val)** | **E5**: `(128,64,32)`, **LeakyReLU**, Adam `1e-3`, Ep `~6` | **E3**: `(128,64,32)`, **ReLU**, Adam `1e-3`, Ep `17` (`59,4s`) |
| **Output & Loss** | `3` neuron, Softmax, `CrossEntropyLoss` | `1` neuron, Sigmoid, `BCEWithLogitsLoss` |
| **Hasil Validasi Terbaik** | Val Acc `0,773 ± 0,004`, Val Macro-F1 **`0,712 ± 0,004`** | Val Acc `0,99997`, Val F1 **`0,99998`**, AUC `1,00000` |
| **Hasil Test Akhir** | Acc **`0,792`**, Macro-F1 **`0,735`**, Weighted-F1 `0,788` | Acc **`0,99989`**, Prec `0,99980`, Rec `1,00000`, F1 **`0,99990`** |
| **Catatan Krusial** | Enrolled F1 `0,522`; Class Weight naikkan Recall `0,50 → 0,77` | Hanya **4 salah** dari `35.370` (4 phishing lolos, 0 leg. diblokir) |
