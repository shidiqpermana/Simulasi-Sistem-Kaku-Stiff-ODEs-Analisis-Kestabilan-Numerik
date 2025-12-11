# Robertson's Stiff ODE Analysis

Aplikasi interaktif untuk menganalisis sistem persamaan diferensial kaku (stiff) Robertson menggunakan Python, NumPy, SciPy, dan Streamlit.

## 📋 Deskripsi

Aplikasi ini menganalisis Robertson's Stiff ODE Problem dengan:
- Definisi fungsi persamaan diferensial dan Jacobian
- Demonstrasi ketidakstabilan Metode Euler
- Perbandingan berbagai solver dari `scipy.integrate.solve_ivp` (RK45, BDF, Radau)
- Visualisasi dan analisis kinerja

## 🚀 Instalasi

1. Clone repository ini atau download file-file yang diperlukan

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 💻 Menjalankan Aplikasi

### Streamlit App
```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser default pada `http://localhost:8501`

### Jupyter Notebook
Buka `Robertson_Stiff_ODE_Analysis.ipynb` di Jupyter Notebook atau JupyterLab

## 📁 Struktur File

```
.
├── app.py                              # Aplikasi Streamlit
├── Robertson_Stiff_ODE_Analysis.ipynb   # Jupyter Notebook
├── requirements.txt                    # Dependencies Python
├── .gitignore                          # Git ignore file
└── README.md                           # Dokumentasi
```

## 🔧 Fitur

### Aplikasi Streamlit
- **Beranda**: Informasi tentang sistem dan metode solver
- **Ketidakstabilan Euler**: Demonstrasi blow-up dengan Metode Euler
- **Perbandingan Solver**: Perbandingan RK45, BDF, dan Radau
- **Visualisasi Lengkap**: Analisis komprehensif dengan semua visualisasi

### Kontrol Interaktif
- Slider untuk mengatur waktu akhir simulasi
- Kontrol jumlah titik evaluasi
- Pengaturan tolerance (relative dan absolute)
- Kontrol kondisi awal
- Pilihan metode solver yang akan dijalankan

## 📊 Sistem Persamaan

Robertson's Stiff ODE Problem:

$$\begin{aligned}
\frac{dy_1}{dt} &= -0.04 y_1 + 10^4 y_2 y_3 \\
\frac{dy_2}{dt} &= 0.04 y_1 - 10^4 y_2 y_3 - 3 \times 10^7 y_2^2 \\
\frac{dy_3}{dt} &= 3 \times 10^7 y_2^2
\end{aligned}$$

dengan kondisi awal $y(0) = [1, 0, 0]$.

## 🎯 Metode Solver

1. **RK45**: Runge-Kutta 4/5 (Eksplisit, adaptif)
2. **BDF**: Backward Differentiation Formula (Implisit, untuk sistem stiff)
3. **Radau**: Implisit, khusus untuk sistem stiff

## 📝 Catatan

- Aplikasi dioptimasi untuk kecepatan komputasi dengan interval waktu yang dapat disesuaikan
- Menggunakan Jacobian analitis untuk meningkatkan efisiensi solver implisit
- Visualisasi menggunakan log scale untuk variabel dengan nilai sangat kecil

## 📄 Lisensi

Proyek ini dibuat untuk keperluan edukasi dan penelitian.

## 👤 Author

Dibuat untuk praktikum pemodelan.

