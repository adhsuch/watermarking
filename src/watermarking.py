import cv2
import numpy as np

def embed_dct_watermark(host_path, watermark_path, alpha=10):
    """
    Menyisipkan watermark biner ke dalam komponen frekuensi menengah (mid-band) DCT 
    pada blok 8x8 dari channel Luminance (Y) citra host.
    """
    # 1. Load citra host dan ubah ke YCrCb untuk memproses komponen pencahayaan (Y)
    host_bgr = cv2.imread(host_path)
    if host_bgr is None:
        raise FileNotFoundError(f"File host {host_path} tidak ditemukan.")
    
    host_ycrcb = cv2.cvtColor(host_bgr, cv2.COLOR_BGR2YCrCb)
    y_channel = host_ycrcb[:, :, 0].astype(np.float32)
    
    # 2. Load dan ubah watermark menjadi biner murni (0 atau 1)
    wm_gray = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)
    if wm_gray is None:
        raise FileNotFoundError(f"File watermark {watermark_path} tidak ditemukan.")
    
    h, w = y_channel.shape[:2]
    # Ukuran watermark disesuaikan dengan jumlah blok 8x8 yang tersedia
    wm_w = w // 8
    wm_h = h // 8
    wm_resized = cv2.resize(wm_gray, (wm_w, wm_h))
    _, wm_bin = cv2.threshold(wm_resized, 127, 1, cv2.THRESH_BINARY)
    
    # 3. Proses Embedding per blok 8x8
    watermarked_y = y_channel.copy()
    
    # Koordinat koefisien mid-band dalam blok 8x8 (misal pilihan populer: posisi (4,3))
    # Kamu bisa menyesuaikan posisi frekuensi tengah ini sesuai kesepakatan di lab/kelas
    freq_row, freq_col = 4, 3
    
    for i in range(wm_h):
        for j in range(wm_w):
            # Ambil blok 8x8
            sub_block = watermarked_y[i*8:(i+1)*8, j*8:(j+1)*8]
            
            # Transformasikan ke ranah frekuensi menggunakan DCT
            dct_block = cv2.dct(sub_block)
            
            # Sisipkan bit watermark ke koefisien mid-band
            # Jika bit watermark adalah 1, tambahkan nilai alfa; jika 0, kurangkan nilainya
            if wm_bin[i, j] == 1:
                dct_block[freq_row, freq_col] += alpha
            else:
                dct_block[freq_row, freq_col] -= alpha
                
            # Kembalikan ke ranah spasial menggunakan IDCT
            watermarked_y[i*8:(i+1)*8, j*8:(j+1)*8] = cv2.idct(dct_block)
            
    # Gabungkan kembali channel warna
    watermarked_y = np.clip(watermarked_y, 0, 255).astype(np.uint8)
    host_ycrcb[:, :, 0] = watermarked_y
    watermarked_bgr = cv2.cvtColor(host_ycrcb, cv2.COLOR_YCrCb2BGR)
    
    return watermarked_bgr, wm_bin

def extract_dct_watermark(watermarked_bgr, original_host_path):
    """
    Mengekstrak watermark dari citra ter-watermark dengan membandingkan 
    koefisien DCT-nya terhadap citra host asli (Informed Watermarking).
    """
    orig_bgr = cv2.imread(original_host_path)
    orig_ycrcb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2YCrCb)
    orig_y = orig_ycrcb[:, :, 0].astype(np.float32)
    
    wm_ycrcb = cv2.cvtColor(watermarked_bgr, cv2.COLOR_BGR2YCrCb)
    wm_y = wm_ycrcb[:, :, 0].astype(np.float32)
    
    h, w = orig_y.shape[:2]
    wm_w = w // 8
    wm_h = h // 8
    extracted_wm = np.zeros((wm_h, wm_w), dtype=np.uint8)
    
    freq_row, freq_col = 4, 3
    
    for i in range(wm_h):
        for j in range(wm_w):
            block_orig = orig_y[i*8:(i+1)*8, j*8:(j+1)*8]
            block_wm = wm_y[i*8:(i+1)*8, j*8:(j+1)*8]
            
            dct_orig = cv2.dct(block_orig)
            dct_wm = cv2.dct(block_wm)
            
            # Bandingkan nilai koefisien frekuensi untuk menentukan bit 0 atau 1
            if dct_wm[freq_row, freq_col] > dct_orig[freq_row, freq_col]:
                extracted_wm[i, j] = 1
            else:
                extracted_wm[i, j] = 0
                
    return extracted_wm * 255

def calculate_accuracy(original_binary_wm, extracted_wm):
    """
    Menghitung akurasi kecocokan bit antara watermark asli dan hasil ekstraksi.
    """
    _, wm1 = cv2.threshold(original_binary_wm, 0, 1, cv2.THRESH_BINARY)
    _, wm2 = cv2.threshold(extracted_wm, 127, 1, cv2.THRESH_BINARY)
    
    matching_pixels = np.sum(wm1 == wm2)
    return (matching_pixels / wm1.size) * 100