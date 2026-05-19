import os
import cv2
import matplotlib.pyplot as plt
from watermarking import embed_dct_watermark, extract_dct_watermark, calculate_accuracy

def run_experiment():
    host_path = "./wajah_placeholder.png"
    watermark_path = "./zzz watermark light.png"
    output_dir = "./output_results"
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(host_path) or not os.path.exists(watermark_path):
        print("[ERROR] Pastikan file 'wajah_placeholder.png' dan 'zzz watermark light.png' ada di folder utama.")
        return

    print("[1] Menyisipkan Watermark ke ranah frekuensi DCT...")
    # alpha=15 mendefinisikan kekuatan penyisipan koefisien watermark
    watermarked_img, orig_binary_wm = embed_dct_watermark(host_path, watermark_path, alpha=15)
    
    # Simpan format BMP sebagai kontrol pembanding (Lossless)
    bmp_path = os.path.join(output_dir, "result_watermarked.bmp")
    cv2.imwrite(bmp_path, watermarked_img)
    
    # Simpan format JPEG dengan variasi Quality Factor (QF)
    qf_list = [100, 90, 70, 50, 30, 10]
    jpeg_paths = {}
    for qf in qf_list:
        jpg_path = os.path.join(output_dir, f"result_qf_{qf}.jpg")
        cv2.imwrite(jpg_path, watermarked_img, [int(cv2.IMWRITE_JPEG_QUALITY), qf])
        jpeg_paths[qf] = jpg_path
    print("[2] File BMP dan seluruh variasi QF JPEG sukses dibuat.")

    print("[3] Mengekstrak watermark dari tiap tingkat kompresi...")
    # Ekstraksi dari BMP
    img_bmp = cv2.imread(bmp_path)
    ext_wm_bmp = extract_dct_watermark(img_bmp, host_path)
    acc_bmp = calculate_accuracy(orig_binary_wm, ext_wm_bmp)
    
    results = {"BMP (No Compression)": acc_bmp}
    extracted_images = {"BMP (No Compression)": ext_wm_bmp}
    
    # Ekstraksi dari masing-masing QF JPEG
    for qf, path in jpeg_paths.items():
        img_jpg = cv2.imread(path)
        ext_wm_jpg = extract_dct_watermark(img_jpg, host_path)
        acc_jpg = calculate_accuracy(orig_binary_wm, ext_wm_jpg)
        
        results[f"JPEG QF {qf}"] = acc_jpg
        extracted_images[f"JPEG QF {qf}"] = ext_wm_jpg

    # Menampilkan Tabel Hasil di Terminal
    print("\n=============================================")
    print(f"{'Skenario Kompresi':<25} | {'Akurasi Ekstraksi':<15}")
    print("---------------------------------------------")
    for label, acc in results.items():
        print(f"{label:<25} | {acc:.2f}%")
    print("=============================================")

    # Visualisasi Matplotlib
    plt.figure(figsize=(14, 7))
    plt.subplot(2, 4, 1)
    plt.imshow(orig_binary_wm * 255, cmap='gray')
    plt.title("Watermark Asli")
    plt.axis('off')
    
    for i, (label, img) in enumerate(extracted_images.items(), start=2):
        plt.subplot(2, 4, i)
        plt.imshow(img, cmap='gray')
        plt.title(f"{label}\nAcc: {results[label]:.2f}%")
        plt.axis('off')
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "analisis_visual_dct.png"))
    print(f"[4] Grafik visualisasi disimpan di: {output_dir}/analisis_visual_dct.png")
    plt.show()

if __name__ == "__main__":
    run_experiment()