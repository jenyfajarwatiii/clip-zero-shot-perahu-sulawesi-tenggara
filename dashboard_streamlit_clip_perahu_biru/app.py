import streamlit as st
import pandas as pd, numpy as np, plotly.express as px, plotly.graph_objects as go
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).parent; R=ROOT/"hasil_penelitian"
st.set_page_config(page_title="CLIP Perahu Tradisional",page_icon="🚤",layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--navy:#082f49;--blue:#075985;--ocean:#0284c7;--cyan:#38bdf8;--ink:#123047;}
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:linear-gradient(180deg,#f4faff 0%,#f8fbff 45%,#eef6fb 100%);color:var(--ink);}
.block-container{padding-top:1.25rem;padding-bottom:2.4rem;max-width:1500px;}
[data-testid="stHeader"]{background:rgba(244,250,255,.85);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#082f49 0%,#0b4568 55%,#075985 100%);border-right:1px solid rgba(255,255,255,.12);}
[data-testid="stSidebar"] *{color:#eff9ff;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#c8e5f5;}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:8px 10px;border-radius:10px;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:rgba(255,255,255,.12);}
[data-testid="stMetric"]{background:linear-gradient(145deg,#fff,#f0f8fd);border:1px solid #d5e8f4;border-radius:16px;padding:15px 17px;box-shadow:0 5px 18px rgba(8,47,73,.055);}
[data-testid="stMetricLabel"]{color:#527087;font-weight:600;}[data-testid="stMetricValue"]{color:#075985;font-weight:800;}
[data-testid="stExpander"]{background:#fff;border:1px solid #d9eaf4;border-radius:13px;}
.stButton>button,.stDownloadButton>button{background:linear-gradient(100deg,#075985,#0284c7);color:white;border:0;border-radius:11px;font-weight:700;padding:.55rem 1rem;box-shadow:0 4px 12px rgba(2,132,199,.18);}
.stButton>button:hover,.stDownloadButton>button:hover{background:linear-gradient(100deg,#064767,#0369a1);color:white;border:0;}
[data-testid="stFileUploader"]{background:#fff;border:1px dashed #8bbbd6;border-radius:15px;padding:12px;}
h1,h2,h3{color:#0b3b59;letter-spacing:-.025em;}h1{font-weight:800;}h2{font-weight:750;}h3{font-weight:700;}
.hero{position:relative;overflow:hidden;padding:2.1rem 2.2rem;border-radius:23px;background:linear-gradient(115deg,#082f49 0%,#075985 55%,#0ea5c9 100%);color:white;box-shadow:0 14px 32px rgba(7,89,133,.2);margin:0 0 1.25rem;}
.hero:after{content:'';position:absolute;width:260px;height:260px;border:1px solid rgba(255,255,255,.17);border-radius:50%;right:-45px;top:-100px;box-shadow:0 0 0 28px rgba(255,255,255,.04),0 0 0 58px rgba(255,255,255,.035);}
.hero h1{color:white;font-size:2.15rem;line-height:1.18;margin:0;max-width:850px;}.hero p{color:#d9f2ff;font-size:1rem;margin:.65rem 0 0;max-width:850px;}
.hero-kicker{font-size:.75rem;letter-spacing:.16em;text-transform:uppercase;font-weight:800;color:#a5e8ff;margin-bottom:.55rem;}
.section-kicker{color:#0284c7;text-transform:uppercase;font-size:.72rem;letter-spacing:.13em;font-weight:800;margin-bottom:.2rem;}
div[data-testid="stAlert"]{border-radius:13px;}hr{border-color:#d7e8f2;}
</style>""",unsafe_allow_html=True)
def csv(n):
 p=R/n
 return pd.read_csv(p) if p.exists() else pd.DataFrame()
def image_art(n,caption=None):
 p=R/n
 if p.exists(): st.image(str(p),caption=caption or n,use_container_width=True)
def pct(x): return f"{x*100:.2f}%"
pages=["Beranda","Dataset","Preprocessing","Model & Prompt","Evaluasi","Kesalahan Prediksi","Demo Prediksi","Deskripsi Visual","Kesimpulan"]
st.sidebar.markdown("<div style='padding:10px 4px 18px'><div style='font-size:2rem'>🚤</div><div style='font-size:1.12rem;font-weight:800;letter-spacing:-.02em'>CLIP PERAHU</div><div style='font-size:.75rem;color:#b9e7f8'>TRADISI PESISIR SULAWESI TENGGARA</div></div>",unsafe_allow_html=True)
st.sidebar.markdown("<div style='font-size:.7rem;font-weight:800;letter-spacing:.14em;color:#8bdcff;margin:4px 0 8px'>MENU DASHBOARD</div>",unsafe_allow_html=True)
page=st.sidebar.radio("Navigasi",pages,label_visibility="collapsed")
st.sidebar.markdown("<div style='margin-top:22px;padding:12px;border:1px solid rgba(255,255,255,.18);border-radius:12px;background:rgba(255,255,255,.07);font-size:.78rem;color:#d7f0fc'>Eksperimen CLIP Zero-Shot<br><b>3 kelas perahu</b><br>Bagan · Koli-koli · Katinting</div>",unsafe_allow_html=True)
dist=csv("distribusi_dataset.csv"); ev=csv("hasil_evaluasi_utama.csv")
pred=csv("prediksi_semua_konfigurasi.csv")
selected=pred[(pred.split=="test")&(pred.model=="openai/clip-vit-large-patch14")&(pred.view=="multi_view")&(pred.strategi=="visual")] if not pred.empty else pd.DataFrame()
if page=="Beranda":
 st.markdown('<div class="hero"><div class="hero-kicker">Computer Vision · Vision-Language Model</div><h1>Identifikasi Perahu Tradisional Pesisir Sulawesi Tenggara</h1><p>Dashboard analisis klasifikasi citra menggunakan CLIP Zero-Shot Learning — eksplorasi dataset, strategi prompt, evaluasi model, dan demonstrasi prediksi.</p></div>',unsafe_allow_html=True)
 st.write("Jelajahi karakteristik tiga jenis perahu, pahami proses pencocokan gambar-teks CLIP, dan tinjau performa eksperimen berdasarkan data penelitian.")
 st.markdown("<div class='section-kicker'>Ringkasan penelitian</div>",unsafe_allow_html=True)
 c=st.columns(4)
 c[0].metric("Jumlah dataset",int(dist.Jumlah.sum()) if not dist.empty else "—")
 c[1].metric("Data testing",65)
 c[2].metric("Accuracy testing",pct(float(ev.loc[ev.Metrik=="accuracy","Nilai"].iloc[0])) if not ev.empty else "—")
 c[3].metric("Macro F1",pct(float(ev.loc[ev.Metrik=="f1_macro","Nilai"].iloc[0])) if not ev.empty else "—")
 st.subheader("Distribusi tiga kelas")
 if not dist.empty:
  a,b=st.columns([1,1]); a.plotly_chart(px.bar(dist,x="Kelas",y="Jumlah",color="Kelas",text="Jumlah"),use_container_width=True); b.plotly_chart(px.pie(dist,names="Kelas",values="Jumlah",hole=.48),use_container_width=True)
 st.subheader("Alur klasifikasi")
 st.plotly_chart(go.Figure(go.Sankey(node=dict(label=["Foto perahu","Preprocessing multi-view","Image Encoder CLIP","Cosine similarity","Text Encoder CLIP","Prediksi kelas"],pad=18,thickness=18),link=dict(source=[0,1,2,4,3],target=[1,2,3,3,5],value=[1]*5))).update_layout(height=280),use_container_width=True)
 st.info("Konfigurasi terpilih berdasarkan hasil notebook: CLIP ViT-Large-Patch14 + multi_view + prompt visual.")
elif page=="Dataset":
 st.title("Eksplorasi Dataset")
 if not dist.empty:
  st.dataframe(dist,use_container_width=True,hide_index=True)
  st.plotly_chart(px.bar(dist,x="Kelas",y="Jumlah",color="Kelas",text="Persentase",hover_data=["Persentase"]),use_container_width=True)
 image_art("distribusi_dataset.png","Visualisasi distribusi dataset dari notebook")
 inv=csv("daftar_data_dan_split.csv")
 if not inv.empty:
  st.subheader("Inventaris citra")
  cl=st.selectbox("Kelas",["Semua"]+sorted(inv.label.dropna().unique().tolist()))
  sp=st.selectbox("Pembagian data",["Semua"]+sorted(inv.split.dropna().unique().tolist()))
  if cl!="Semua": inv=inv[inv.label==cl]
  if sp!="Semua": inv=inv[inv.split==sp]
  q=st.text_input("Cari nama file")
  if q: inv=inv[inv.file.str.contains(q,case=False,na=False)]
  st.caption(f"{len(inv)} baris ditampilkan")
  st.dataframe(inv.drop(columns=["path"],errors="ignore"),use_container_width=True,hide_index=True)
  st.download_button("Unduh CSV hasil filter",inv.to_csv(index=False).encode(),"inventaris_filter.csv","text/csv")
 st.caption("ZIP hasil penelitian berisi inventaris dan visualisasi ringkasan, bukan kumpulan foto asli. Karena itu galeri foto asli belum dapat ditampilkan.")
elif page=="Preprocessing":
 st.title("Preprocessing & Pemeriksaan Dataset")
 inv=csv("daftar_data_dan_split.csv"); bad=csv("file_bermasalah.csv"); near=csv("pasangan_mirip.csv")
 a,b,c=st.columns(3); a.metric("Jumlah gambar terinventaris",len(inv)); b.metric("File bermasalah",len(bad)); c.metric("Pasangan mirip terdeteksi",len(near))
 st.markdown("**Mode yang diuji:** `center_crop`, `pad`, dan `multi_view`.")
 image_art("preprocessing.png","Ilustrasi preprocessing dari notebook")
 st.write("Inventaris menyimpan format, mode warna, ukuran, hash MD5, perceptual hash, grup, dan split.")
 with st.expander("Pasangan gambar mirip"): st.dataframe(near,use_container_width=True)
 with st.expander("File bermasalah"): st.dataframe(bad,use_container_width=True)
 st.dataframe(inv.groupby(["split","label"]).size().rename("jumlah").reset_index(),use_container_width=True)
elif page=="Model & Prompt":
 st.title("Model CLIP dan Strategi Prompt")
 cfg=csv("konfigurasi_eksperimen.csv")
 if not cfg.empty: st.dataframe(cfg,use_container_width=True,hide_index=True)
 st.markdown("**Konfigurasi terpilih:** `openai/clip-vit-large-patch14`, `multi_view`, strategi `visual`.")
 st.write("CLIP membandingkan embedding citra dengan embedding teks. Kelas dengan cosine similarity tertinggi menjadi prediksi di antara tiga label yang disediakan.")
 st.latex(r"\\mathrm{cosine}(I,T)=\\frac{I\\cdot T}{\\|I\\|\\|T\\|}")
 prompts=csv("daftar_prompt.csv")
 if not prompts.empty:
  st.subheader("Daftar prompt eksperimen")
  strategy=st.selectbox("Strategi prompt",sorted(prompts.strategi.unique()))
  st.dataframe(prompts[prompts.strategi==strategy],use_container_width=True,hide_index=True)
 image_art("perbandingan_prompt.png","Perbandingan strategi prompt dari notebook")
elif page=="Evaluasi":
 st.title("Evaluasi Model pada Data Testing")
 if not ev.empty:
  metrics={r.Metrik:r.Nilai for _,r in ev.iterrows()}
  keys=["accuracy","precision_macro","recall_macro","f1_macro"]
  cc=st.columns(4)
  for col,k in zip(cc,keys): col.metric(k.replace("_"," ").title(),pct(metrics[k]))
  st.caption("Accuracy dan F1 macro berasal dari 65 gambar testing. Interval kepercayaan tersedia untuk accuracy dan F1 macro.")
  st.dataframe(ev,use_container_width=True,hide_index=True)
  st.write("Interval kepercayaan 95% ditampilkan pada kolom CI95 bawah dan CI95 atas jika dihitung dalam notebook.")
  rep=csv("classification_report.csv")
  st.subheader("Classification report per kelas")
  st.dataframe(rep,use_container_width=True,hide_index=True)
  if not rep.empty:
   cls=rep[rep.iloc[:,0].isin(["Bagan","Koli-koli","Katinting"])]
   long=cls.melt(id_vars=cls.columns[0],value_vars=["precision","recall","f1-score"],var_name="Metrik",value_name="Skor")
   st.plotly_chart(px.bar(long,x=cls.columns[0],y="Skor",color="Metrik",barmode="group",text_auto=".3f"),use_container_width=True)
 comp=csv("perbandingan_prompt.csv")
 if not comp.empty:
  st.subheader("Perbandingan strategi prompt")
  part=st.radio("Subset",["test","dev"],horizontal=True)
  d=comp[comp.data==part]
  st.plotly_chart(px.bar(d,x="strategi",y="f1_macro",color="strategi",text_auto=".3f",title=f"Macro F1 pada {part}"),use_container_width=True)
  st.dataframe(d,use_container_width=True,hide_index=True)
 image_art("confusion_matrix.png","Confusion matrix utama")
 image_art("confusion_matrix_per_prompt.png","Confusion matrix per strategi prompt")
 base=csv("peningkatan_vs_baseline.csv")
 if not base.empty: st.subheader("Peningkatan dibanding baseline"); st.dataframe(base,use_container_width=True,hide_index=True)
elif page=="Kesalahan Prediksi":
 st.title("Analisis Kesalahan Prediksi")
 if not selected.empty:
  wrong=selected[selected.benar.astype(str).str.lower().isin(["false","0"])]
  st.metric("Prediksi salah pada konfigurasi terpilih",len(wrong))
  st.dataframe(wrong[["file","label","prediksi","sim_bagan","sim_koli_koli","sim_katinting","margin"]],use_container_width=True,hide_index=True)
  st.download_button("Unduh daftar prediksi salah",wrong.to_csv(index=False).encode(),"prediksi_salah.csv","text/csv")
  st.write("Kesalahan terbesar yang tercatat pada ringkasan notebook: sebagian citra Katinting diprediksi sebagai Bagan.")
 image_art("contoh_salah.png","Contoh kesalahan prediksi dari notebook")
elif page=="Demo Prediksi":
 st.title("Coba Klasifikasi Foto Perahu")
 st.warning("Prediksi unggahan hanya demonstrasi, bukan bagian dari evaluasi testing.")
 upload=st.file_uploader("Unggah gambar JPG, JPEG, atau PNG",type=["jpg","jpeg","png","webp"])
 if upload:
  im=Image.open(upload).convert("RGB"); st.image(im,caption="Gambar yang diunggah",use_container_width=True)
  if st.button("Prediksi dengan CLIP",type="primary"):
   with st.spinner("Memuat model dan menghitung similarity..."):
    try:
     import torch
     from transformers import CLIPModel,CLIPProcessor
     @st.cache_resource
     def load(mid):
      m=CLIPModel.from_pretrained(mid); p=CLIPProcessor.from_pretrained(mid); m.eval(); return m,p
     model,processor=load("openai/clip-vit-large-patch14")
     prompt_df=csv("daftar_prompt.csv"); prompt_df=prompt_df[prompt_df.strategi=="visual"]
     labels=["Bagan","Koli-koli","Katinting"]
     texts=[]
     for lab in labels:
      rows=prompt_df[prompt_df.kelas.str.lower()==lab.lower()]
      texts.append(rows.prompt.iloc[0] if len(rows) else f"a photo of a {lab.lower()} boat")
     inp=processor(text=texts,images=im,return_tensors="pt",padding=True)
     with torch.no_grad(): logits=model(**inp).logits_per_image[0].cpu().numpy()
     vals=np.exp(logits-logits.max()); vals=vals/vals.sum()
     idx=int(vals.argmax()); st.success(f"Prediksi: {labels[idx]}")
     scores=pd.DataFrame({"Kelas":labels,"Skor relatif (softmax)":vals})
     st.plotly_chart(px.bar(scores,x="Kelas",y="Skor relatif (softmax)",color="Kelas",text_auto=".3f"),use_container_width=True)
     st.caption("Skor relatif softmax dari logit CLIP, bukan probabilitas terkalibrasi. Prompt diambil dari strategi visual pada daftar_prompt.csv.")
    except Exception as e: st.error(f"Demo gagal dijalankan: {e}")
 st.caption("Model pretrained diunduh saat pertama kali dijalankan; diperlukan koneksi internet.")
elif page=="Deskripsi Visual":
 st.title("Pencocokan Deskripsi Visual")
 desc=csv("hasil_deskripsi.csv")
 if not desc.empty:
  a,b=st.columns(2); a.metric("Jumlah pasangan gambar-deskripsi",len(desc)); b.metric("Deskripsi sesuai label",pct(desc.sesuai_kelas.astype(bool).mean()))
  lab=st.selectbox("Filter label gambar",["Semua"]+sorted(desc.label.unique()))
  if lab!="Semua": desc=desc[desc.label==lab]
  st.dataframe(desc,use_container_width=True,hide_index=True)
  st.plotly_chart(px.box(desc,x="kelas_deskripsi",y="similarity",color="label",title="Skor similarity menurut kelas deskripsi"),use_container_width=True)
 image_art("ciri_visual.png","Ringkasan ciri visual dari hasil penelitian")
 image_art("skor_similarity.png","Visualisasi skor similarity")
elif page=="Kesimpulan":
 st.title("Kesimpulan Hasil Eksperimen")
 txt=R/"analisis_hasil.txt"
 if txt.exists(): st.text(txt.read_text(encoding="utf-8"))
 st.subheader("Ringkasan utama")
 st.markdown("- Strategi prompt utama: **visual**.\n- Konfigurasi terpilih: **CLIP ViT-Large-Patch14 + multi_view + visual**.\n- Data testing: **65 gambar**.\n- Accuracy: **93,85%**.\n- Macro F1: **93,88%**.")
 st.caption("Angka di atas mengikuti file analisis_hasil.txt dan hasil_evaluasi_utama.csv yang diunggah. Generalisasi perlu diuji lagi pada data eksternal yang lebih beragam.")
