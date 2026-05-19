# Analisis Ketahanan Image Watermarking Berbasis DCT terhadap Kompresi JPEG

Repositori ini dibuat untuk memenuhi Tugas Minggu 2 Mei pada mata kuliah Sistem Multimedia. Proyek ini mensimulasikan proses penyisipan (*embedding*) watermark biner ke dalam citra *host* (foto wajah) menggunakan metode **DCT (Discrete Cosine Transform)** pada blok $8 \times 8$, lalu menguji tingkat ketahanannya (*robustness*) terhadap efek kuantisasi dari berbagai tingkatan *Quality Factor* (QF) kompresi JPEG.

---

## 🚀 Identitas Mahasiswa
* **Nama:** [Nama Kamu]
* **NIM:** 18224030
* **Program Studi:** Sistem dan Teknologi Informasi (STI)
* **Institusi:** Institut Teknologi Bandung

---

## 🛠️ Prasyarat & Instalasi Lokal

Proyek ini berjalan menggunakan isolasi lingkungan Python (*Virtual Environment*) di Windows.

1. **Aktivasi Virtual Environment (Jika belum aktif):**
   Buka PowerShell di VS Code pada direktori proyek, lalu jalankan:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   .\venv\Scripts\activate