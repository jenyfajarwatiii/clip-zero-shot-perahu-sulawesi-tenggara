# Dashboard CLIP Perahu Tradisional — Tema Biru

Dashboard Streamlit dengan tema biru laut, navy, cyan, dan putih.

## Menjalankan aplikasi
1. Ekstrak ZIP.
2. Buka terminal di folder proyek.
3. Jalankan `pip install -r requirements.txt`.
4. Jalankan `streamlit run app.py`.

Folder `hasil_penelitian/` sudah berisi file CSV dan visualisasi dari ZIP eksperimen yang diberikan.

## Fitur
- Beranda ringkasan penelitian dan alur CLIP.
- Eksplorasi dataset dan inventaris.
- Preprocessing dan pemeriksaan data.
- Model CLIP dan strategi prompt.
- Evaluasi testing, classification report, confusion matrix, dan perbandingan prompt.
- Analisis kesalahan prediksi.
- Demo upload gambar menggunakan CLIP pretrained.
- Pencocokan deskripsi visual dan kesimpulan.

Catatan: demo prediksi membutuhkan koneksi internet saat pertama kali mengunduh model Hugging Face. Skor softmax/logit bukan probabilitas terkalibrasi.
