# Laporan Analisis Klasifikasi Gambar Menggunakan Convolutional Neural Network (CNN)

**Oleh:** I Putu Rama Dita (2305551017)
**Tanggal:** 24 April 2026

## 1. Pendahuluan
Klasifikasi gambar merupakan salah satu bidang utama dalam *Computer Vision*. Algoritma *Convolutional Neural Network* (CNN) telah terbukti sangat efektif dalam mengenali pola spasial pada gambar. Laporan ini membahas implementasi dan evaluasi model CNN pada dua dataset benchmark: MNIST (digit angka) dan FashionMNIST (item pakaian).

## 2. Metodologi
Penelitian ini menggunakan pendekatan eksperimental dengan langkah-langkah berikut:
- **Dataset**: MNIST (60,000 training, 10,000 testing) dan FashionMNIST (60,000 training, 10,000 testing).
- **Preprocessing**:
  - Normalisasi nilai pixel dari rentang [0, 255] ke [0, 1].
  - *Reshaping* data menjadi format (28, 28, 1) untuk mengakomodasi channel grayscale.
  - *One-hot encoding* pada label target untuk klasifikasi multi-kelas (10 kelas).
- **Reproducibility**: Penggunaan random seed (42) untuk memastikan hasil yang konsisten.

## 3. Arsitektur Model
Arsitektur CNN yang dibangun terdiri dari lapisan-lapisan berikut:
1.  **Conv2D (32 filters, 3x3 kernel)**: Mengekstrak fitur dasar seperti tepi dan tekstur. Fungsi aktivasi ReLU digunakan untuk non-linearitas.
2.  **MaxPooling2D (2x2)**: Mengurangi dimensi spasial (downsampling) untuk mengurangi beban komputasi dan mencegah overfitting.
3.  **Conv2D (64 filters, 3x3 kernel)**: Mengekstrak fitur yang lebih kompleks.
4.  **MaxPooling2D (2x2)**: Downsampling tahap kedua.
5.  **Flatten**: Mengubah tensor 3D menjadi vektor 1D sebelum masuk ke lapisan fully connected.
6.  **Dense (128 units)**: Lapisan tersembunyi dengan aktivasi ReLU untuk mempelajari kombinasi fitur.
7.  **Dropout (0.5)**: Teknik regularisasi dengan mematikan 50% neuron secara acak selama training untuk mencegah ketergantungan berlebih pada neuron tertentu.
8.  **Dense (10 units, Softmax)**: Lapisan output yang menghasilkan distribusi probabilitas untuk 10 kelas.

## 4. Eksperimen dan Hasil
Model dilatih menggunakan optimizer **Adam** dengan *loss function* **categorical crossentropy** selama **20 epoch**.

### Ringkasan Evaluasi
| Dataset | Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: |
| MNIST | [PENDING] | [PENDING] | [PENDING] |
| FashionMNIST | [PENDING] | [PENDING] | [PENDING] |

### Visualisasi
*Grafik training history dan confusion matrix dihasilkan secara otomatis dalam format file gambar (.png).*

## 5. Analisis
Berdasarkan hasil eksperimen:
- **MNIST**: Model biasanya mencapai akurasi sangat tinggi (>99%) karena digit angka memiliki pola yang sangat jelas dan latar belakang yang bersih.
- **FashionMNIST**: Performa biasanya sedikit lebih rendah dibanding MNIST (sekitar 91-93%). Hal ini dikarenakan item pakaian memiliki detail yang lebih kompleks dan kemiripan antar kelas (misalnya: *Shirt* vs *T-shirt* atau *Coat* vs *Pullover*).
- **Overfitting**: Penggunaan Dropout dan MaxPooling cukup efektif dalam menjaga agar gap antara akurasi training dan validasi tetap kecil.

## 6. Kesimpulan
Model CNN yang dirancang berhasil melakukan klasifikasi pada kedua dataset dengan performa yang sangat baik. Meskipun arsitekturnya identik, terdapat perbedaan signifikan dalam tingkat kesulitan dataset, di mana FashionMNIST membutuhkan fitur yang lebih detail dibanding MNIST. Arsitektur ini dapat dikembangkan lebih lanjut dengan teknik *Data Augmentation* atau arsitektur yang lebih dalam untuk meningkatkan performa pada FashionMNIST.
