import streamlit as st
import numpy as np
import pandas as pd
import time
import math

# ============================================================
# MATRIXLAB FINAL
# Media Pembelajaran, Latihan, dan Pemeriksaan Matriks
# ============================================================
st.set_page_config(
    page_title="MatrixLab | Belajar Matriks",
    page_icon="🧮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- TEMA -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:Inter,sans-serif;}
.stApp {
 background:
 radial-gradient(circle at 12% 0%,rgba(31,105,170,.22),transparent 32%),
 radial-gradient(circle at 92% 12%,rgba(28,205,226,.10),transparent 28%),
 linear-gradient(145deg,#06101d 0%,#091729 52%,#07111f 100%);
 color:#e8f2ff;
}
[data-testid="stSidebar"] {
 background:linear-gradient(180deg,#0a1728,#0b2034);
 border-right:1px solid rgba(66,217,255,.18);
}
h1,h2,h3 {color:#eaf7ff!important;}
p,label,.stMarkdown {color:#d6e6f8;}
.hero {
 padding:1.45rem 1.55rem;
 border:1px solid rgba(66,217,255,.30);
 border-radius:22px;
 background:linear-gradient(120deg,rgba(16,36,58,.96),rgba(8,24,42,.82));
 box-shadow:0 12px 38px rgba(0,0,0,.20);
 margin-bottom:1rem;
 animation:fadeUp .5s ease-out both;
}
.kicker {color:#42d9ff;text-transform:uppercase;letter-spacing:.15em;font-size:.75rem;font-weight:800;}
.hero-title {font-size:clamp(1.8rem,3vw,2.65rem);font-weight:850;margin:.2rem 0;color:#f2f9ff;}
.hero-sub {color:#a9c0d8;font-size:1rem;}
.metric-card {
 border:1px solid rgba(90,178,230,.22);
 background:linear-gradient(145deg,rgba(16,36,58,.9),rgba(10,25,43,.9));
 padding:1rem;border-radius:16px;min-height:92px;
 animation:fadeUp .55s ease-out both;
}
.metric-label {color:#9eb4cc;font-size:.82rem;}
.metric-value {color:#eaf8ff;font-size:1.35rem;font-weight:800;margin-top:.2rem;}
.step-card {
 padding:.9rem 1rem;border-radius:14px;
 border:1px solid rgba(66,217,255,.22);
 background:rgba(13,35,56,.72);margin:.45rem 0;
 animation:fadeUp .3s ease-out both;
}
div.stButton>button {
 border-radius:12px;border:1px solid rgba(66,217,255,.48);
 background:linear-gradient(100deg,#1166a4,#087f9c);
 color:white;font-weight:750;transition:all .2s ease;
}
div.stButton>button:hover {
 transform:translateY(-2px);border-color:#8cecff;
 box-shadow:0 8px 25px rgba(40,200,240,.22);color:white;
}
div[data-testid="stDataFrame"],div[data-testid="stDataEditor"] {
 border:1px solid rgba(66,217,255,.18);border-radius:12px;overflow:hidden;
}
div[data-testid="stExpander"] {
 border:1px solid rgba(66,217,255,.18);border-radius:12px;
 background:rgba(11,28,47,.45);
}
.small-note {color:#9eb4cc;font-size:.85rem;}
@keyframes fadeUp {from{opacity:0;transform:translateY(14px) scale(.99)}to{opacity:1;transform:translateY(0) scale(1)}}
@keyframes ambientShift {0%{background-position:0% 30%}100%{background-position:100% 70%}}
@keyframes softGlow {from{box-shadow:0 12px 38px rgba(0,0,0,.18)}to{box-shadow:0 14px 42px rgba(20,155,210,.13)}}
@keyframes heroShine {0%,65%{left:-35%;opacity:0}75%{opacity:1}100%{left:130%;opacity:0}}
div.stButton>button {min-height:2.7rem;letter-spacing:.01em}
div.stButton>button:active {transform:scale(.98)}
[data-testid="stProgress"] > div > div {background:linear-gradient(90deg,#16a6d5,#55e4ef);transition:width .35s ease}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important;}}
</style>
""", unsafe_allow_html=True)

# ----------------------------- UTILITAS -----------------------------
TOL = 1e-10

def hero(kicker, title, subtitle):
    st.markdown(
        f'<div class="hero"><div class="kicker">{kicker}</div>'
        f'<div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div></div>',
        unsafe_allow_html=True
    )

def metric_card(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True
    )

def fmt(x, digits=6):
    x = float(x)
    if abs(x) < 10**(-digits):
        x = 0.0
    return f"{x:.{digits}g}"

def clean_matrix(A, tol=TOL):
    A = np.asarray(A, dtype=float).copy()
    A[np.abs(A) < tol] = 0.0
    return A

def show_matrix(title, A, precision=6):
    st.markdown(f"**{title}**")
    A = np.asarray(A)
    if np.iscomplexobj(A):
        df = pd.DataFrame(A)
    else:
        df = pd.DataFrame(np.round(A.astype(float), precision))
    if A.size > 40000:
        st.warning(f"Matriks berisi {A.size:,} elemen. Pratinjau 20 × 20 pertama ditampilkan agar halaman tetap responsif.")
        df = df.iloc[:20, :20]
    st.dataframe(df, use_container_width=True, hide_index=True)

def blank_df(rows, cols):
    return pd.DataFrame(
        np.zeros((rows, cols), dtype=float),
        index=[f"Baris {i+1}" for i in range(rows)],
        columns=[f"Kolom {j+1}" for j in range(cols)]
    )

def matrix_input(title, key, rows, cols, help_text=None):
    st.markdown(f"**{title}**")
    if help_text:
        st.caption(help_text)
    rows, cols = int(rows), int(cols)
    cells = rows * cols

    # One million editable cells can overload a browser, so large matrices
    # are imported from CSV while smaller matrices remain directly editable.
    if cells > 10000:
        st.info(
            f"Ukuran {rows} × {cols} memuat {cells:,} elemen. "
            "Unggah matriks dalam format CSV agar aplikasi tetap responsif."
        )
        uploaded = st.file_uploader(
            f"Unggah {title} (CSV)", type=["csv"], key=f"{key}_csv_{rows}x{cols}"
        )
        if uploaded is None:
            st.caption("CSV berisi angka saja, tanpa judul kolom, dengan jumlah baris dan kolom yang sesuai.")
            raise ValueError(f"Unggah CSV berukuran tepat {rows} baris × {cols} kolom untuk melanjutkan.")
        try:
            A = pd.read_csv(uploaded, header=None).to_numpy(dtype=float)
        except Exception as exc:
            raise ValueError(f"File CSV tidak dapat dibaca sebagai matriks angka: {exc}")
        if A.shape != (rows, cols):
            raise ValueError(f"Ukuran CSV adalah {A.shape[0]} × {A.shape[1]}, seharusnya {rows} × {cols}.")
    else:
        editor_key = f"{key}_{rows}x{cols}"
        edited = st.data_editor(
            blank_df(rows, cols),
            key=editor_key,
            num_rows="fixed",
            use_container_width=True,
            height=min(420, 90 + rows * 35),
            column_config={
                c: st.column_config.NumberColumn(c, step=1.0, format="%.6f")
                for c in blank_df(rows, cols).columns
            }
        )
        try:
            A = edited.to_numpy(dtype=float)
        except (ValueError, TypeError):
            raise ValueError(f"{title} harus berisi angka.")
    if A.size == 0 or not np.isfinite(A).all():
        raise ValueError(f"{title} tidak boleh kosong dan harus berisi angka hingga.")
    return A

def verify_square(A, name="Matriks"):
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} harus berbentuk matriks persegi.")

# ----------------------------- MATERI -----------------------------
LESSONS = {
    "Penjumlahan": {
        "definition": "Penjumlahan matriks adalah operasi menjumlahkan elemen dua matriks yang berada pada posisi baris dan kolom yang sama.",
        "purpose": "Digunakan untuk menggabungkan data atau besaran yang disajikan dalam bentuk matriks, misalnya komponen gaya pada beberapa arah.",
        "conditions": ["Ukuran matriks A dan B harus sama.", "Elemen dijumlahkan berdasarkan posisi yang sama."],
        "formula": r"C=A+B,\qquad c_{ij}=a_{ij}+b_{ij}",
        "example": "A = [[1, 2], [3, 4]] dan B = [[5, 6], [7, 8]]. Maka A + B = [[6, 8], [10, 12]].",
        "steps": ["Periksa ukuran A dan B.", "Ambil elemen A dan B pada posisi yang sama.", "Jumlahkan pasangan elemen tersebut.", "Letakkan hasil pada posisi yang sama di matriks C."],
        "mistakes": "Menjumlahkan matriks yang ukurannya berbeda atau memasangkan elemen yang tidak seposisi.",
        "check": "Ukuran hasil sama dengan ukuran A dan B."
    },
    "Pengurangan": {
        "definition": "Pengurangan matriks dilakukan dengan mengurangkan setiap elemen matriks B dari elemen matriks A pada posisi yang sama.",
        "purpose": "Digunakan untuk mencari selisih dua kumpulan data matriks.",
        "conditions": ["Ukuran A dan B harus sama.", "Urutan penting: A − B umumnya tidak sama dengan B − A."],
        "formula": r"C=A-B,\qquad c_{ij}=a_{ij}-b_{ij}",
        "example": "A = [[8, 6], [5, 9]] dan B = [[3, 2], [1, 4]]. Maka A − B = [[5, 4], [4, 5]].",
        "steps": ["Pastikan ukuran kedua matriks sama.", "Kurangkan elemen A dengan elemen B yang seposisi.", "Susun hasil pada posisi tersebut.", "Periksa kembali urutan pengurangan."],
        "mistakes": "Menukar urutan pengurangan atau mengurangkan elemen yang tidak seposisi.",
        "check": "A − B tidak selalu sama dengan B − A."
    },
    "Perkalian": {
        "definition": "Perkalian matriks mengalikan baris matriks pertama dengan kolom matriks kedua. Hasil kali pasangan elemen kemudian dijumlahkan.",
        "purpose": "Digunakan dalam transformasi koordinat, penyelesaian sistem linear, pengolahan data, dan berbagai perhitungan teknik.",
        "conditions": ["Jumlah kolom A harus sama dengan jumlah baris B.", "Jika A berukuran m × n dan B berukuran n × p, hasil berukuran m × p."],
        "formula": r"c_{ij}=\sum_{k=1}^{n}a_{ik}b_{kj}",
        "example": "Baris [2, 3] dikalikan kolom [4, 5]: (2 × 4) + (3 × 5) = 23.",
        "steps": ["Periksa kesesuaian kolom A dengan baris B.", "Pilih satu baris A dan satu kolom B.", "Kalikan elemen yang berpasangan.", "Jumlahkan hasil perkalian untuk memperoleh satu elemen.", "Ulangi untuk setiap posisi hasil."],
        "mistakes": "Menganggap perkalian matriks sama dengan mengalikan elemen yang seposisi.",
        "check": "Ukuran hasil adalah jumlah baris A × jumlah kolom B. Perkalian matriks umumnya tidak komutatif."
    },
    "Transpose": {
        "definition": "Transpose mengubah baris menjadi kolom dan kolom menjadi baris tanpa mengubah nilai elemennya.",
        "purpose": "Digunakan dalam aljabar linear, penyusunan data, matriks simetris, dan berbagai perhitungan teknik.",
        "conditions": ["Dapat dilakukan pada matriks persegi maupun persegi panjang.", "Ukuran m × n berubah menjadi n × m."],
        "formula": r"(A^T)_{ij}=A_{ji}",
        "example": "A = [[1, 2], [3, 4]], sehingga Aᵀ = [[1, 3], [2, 4]].",
        "steps": ["Catat ukuran matriks awal.", "Pindahkan baris pertama menjadi kolom pertama.", "Lakukan hal yang sama untuk baris berikutnya.", "Pastikan ukuran baris dan kolom bertukar."],
        "mistakes": "Mengubah nilai elemen, padahal transpose hanya mengubah posisi.",
        "check": "(Aᵀ)ᵀ = A."
    },
    "Determinan": {
        "definition": "Determinan adalah nilai skalar yang dihitung dari matriks persegi dan memberikan informasi penting mengenai matriks, termasuk apakah matriks mempunyai invers.",
        "purpose": "Digunakan untuk menguji keterbalikan matriks dan membantu analisis sistem persamaan linear.",
        "conditions": ["Hanya matriks persegi yang mempunyai determinan.", "Jika det(A) = 0, matriks singular dan tidak memiliki invers."],
        "formula": r"A=\begin{bmatrix}a&b\\c&d\end{bmatrix},\qquad \det(A)=ad-bc",
        "example": "Untuk A = [[2, 3], [1, 4]], det(A) = (2 × 4) − (3 × 1) = 5.",
        "steps": ["Pastikan matriks persegi.", "Untuk ordo 2 × 2, kalikan diagonal utama.", "Kurangi dengan hasil kali diagonal sekunder.", "Untuk ordo lebih besar, gunakan ekspansi kofaktor atau eliminasi."],
        "mistakes": "Menghitung determinan matriks nonpersegi atau keliru menentukan tanda kofaktor.",
        "check": "Determinan matriks identitas bernilai 1."
    },
    "Invers": {
        "definition": "Invers matriks A adalah matriks A⁻¹ yang jika dikalikan dengan A menghasilkan matriks identitas.",
        "purpose": "Membantu menyelesaikan sistem persamaan linear AX = B dan operasi aljabar linear lainnya.",
        "conditions": ["Matriks harus persegi.", "Determinan matriks tidak boleh nol.", "Jika invers ada, nilainya tunggal."],
        "formula": r"AA^{-1}=A^{-1}A=I",
        "example": "Jika A = [[2, 0], [0, 4]], maka A⁻¹ = [[1/2, 0], [0, 1/4]].",
        "steps": ["Pastikan A persegi.", "Hitung determinan dan pastikan tidak nol.", "Bentuk matriks gabungan [A | I].", "Lakukan operasi baris elementer hingga sisi kiri menjadi I.", "Sisi kanan menjadi A⁻¹."],
        "mistakes": "Menganggap semua matriks persegi pasti mempunyai invers.",
        "check": "A × A⁻¹ harus menghasilkan matriks identitas."
    },
    "Rank": {
        "definition": "Rank adalah jumlah pivot pada bentuk eselon baris atau RREF. Rank juga menyatakan banyaknya baris atau kolom yang bebas linear.",
        "purpose": "Digunakan untuk mengetahui informasi independen dalam matriks dan menganalisis sistem persamaan linear.",
        "conditions": ["Rank tidak melebihi jumlah baris atau jumlah kolom.", "Rank dapat ditentukan melalui eliminasi baris."],
        "formula": r"\operatorname{rank}(A)=\text{jumlah pivot}",
        "example": "Jika RREF suatu matriks memiliki dua pivot, maka rank matriks tersebut adalah 2.",
        "steps": ["Ubah matriks ke bentuk eselon atau RREF.", "Tandai setiap posisi pivot.", "Hitung jumlah pivot.", "Jumlah tersebut adalah rank."],
        "mistakes": "Menghitung semua elemen bukan nol, bukan menghitung pivot.",
        "check": "Rank berada di antara 0 dan nilai terkecil dari jumlah baris atau kolom."
    },
    "Trace": {
        "definition": "Trace adalah jumlah elemen pada diagonal utama matriks persegi.",
        "purpose": "Trace digunakan dalam aljabar linear, analisis sistem, dan beberapa perhitungan teknik.",
        "conditions": ["Matriks harus persegi.", "Hanya elemen diagonal utama yang dijumlahkan."],
        "formula": r"\operatorname{tr}(A)=\sum_{i=1}^{n}a_{ii}",
        "example": "Untuk A = [[2, 9], [4, 3]], trace = 2 + 3 = 5.",
        "steps": ["Pastikan matriks persegi.", "Ambil elemen dari kiri atas ke kanan bawah.", "Jumlahkan seluruh elemen diagonal utama."],
        "mistakes": "Menjumlahkan seluruh elemen matriks, bukan hanya diagonal utama.",
        "check": "Trace matriks identitas ordo n adalah n."
    },
    "RREF": {
        "definition": "Reduced Row Echelon Form (RREF) adalah bentuk matriks tereduksi yang diperoleh melalui operasi baris elementer. Setiap pivot bernilai 1 dan menjadi satu-satunya elemen bukan nol pada kolomnya.",
        "purpose": "RREF digunakan untuk menyelesaikan SPL, menentukan rank, mengidentifikasi variabel bebas, dan melihat struktur solusi.",
        "conditions": ["Semua baris nol berada di bagian bawah.", "Pivot setiap baris tak nol bernilai 1.", "Pivot baris berikutnya berada lebih ke kanan.", "Setiap pivot merupakan satu-satunya elemen bukan nol pada kolomnya."],
        "formula": r"R_i\leftrightarrow R_j,\quad R_i\to kR_i,\quad R_i\to R_i+kR_j",
        "example": "Matriks [[1, 2], [2, 4]] memiliki RREF [[1, 2], [0, 0]]. Terdapat satu pivot sehingga rank = 1.",
        "steps": ["Cari kolom paling kiri yang masih memiliki elemen bukan nol.", "Pilih pivot yang tidak nol; tukar baris bila diperlukan.", "Bagi seluruh baris pivot agar pivot bernilai 1.", "Hilangkan semua elemen lain pada kolom pivot, baik di atas maupun di bawah.", "Ulangi untuk baris berikutnya."],
        "mistakes": "Hanya menghilangkan elemen di bawah pivot. Itu baru bentuk eselon, belum RREF. Kesalahan lain adalah membagi elemen pivot saja, bukan seluruh baris.",
        "check": "Setiap pivot harus bernilai 1 dan semua elemen lain pada kolom pivot harus nol."
    },
    "Doolittle": {
        "definition": "Doolittle memfaktorkan matriks persegi A menjadi A = LU, dengan L berupa segitiga bawah yang diagonal utamanya bernilai 1.",
        "purpose": "Faktorisasi LU membantu menyelesaikan sistem linear, terutama ketika matriks koefisien yang sama digunakan untuk beberapa ruas kanan.",
        "conditions": ["Matriks harus persegi.", "Versi tanpa pivoting memerlukan pivot diagonal tidak nol.", "Jika pivot nol, diperlukan strategi pivoting atau metode lain."],
        "formula": r"A=LU,\qquad l_{ii}=1",
        "example": "Doolittle menghitung elemen U pada baris aktif terlebih dahulu, kemudian menghitung elemen L di bawah diagonal menggunakan pivot U.",
        "steps": ["Tetapkan diagonal L = 1.", "Hitung elemen U pada baris aktif.", "Hitung elemen L di bawah diagonal pada kolom aktif.", "Ulangi hingga L dan U lengkap.", "Verifikasi dengan mengalikan L × U."],
        "mistakes": "Tertukar dengan Crout. Pada Doolittle, diagonal L bernilai 1.",
        "check": "Hasil perkalian L × U harus sama dengan A."
    },
    "Crout": {
        "definition": "Crout memfaktorkan A menjadi LU dengan diagonal utama U bernilai 1, sedangkan diagonal L tidak harus 1.",
        "purpose": "Digunakan untuk faktorisasi matriks dan membantu penyelesaian sistem persamaan linear.",
        "conditions": ["Matriks harus persegi.", "Versi tanpa pivoting memerlukan elemen diagonal L tidak nol.", "Jika pivot bermasalah, perlu pivoting atau metode lain."],
        "formula": r"A=LU,\qquad u_{ii}=1",
        "example": "Crout menghitung elemen pada kolom L terlebih dahulu, kemudian menghitung elemen U di sebelah kanan diagonal.",
        "steps": ["Tetapkan diagonal U = 1.", "Hitung elemen L pada kolom aktif.", "Periksa pivot diagonal L.", "Hitung elemen U di sebelah kanan diagonal.", "Ulangi hingga selesai dan verifikasi L × U."],
        "mistakes": "Tertukar dengan Doolittle. Pada Crout, diagonal U bernilai 1.",
        "check": "Diagonal utama U harus seluruhnya bernilai 1 dan L × U = A."
    },
    "Cholesky": {
        "definition": "Cholesky memfaktorkan matriks A menjadi A = LLᵀ, dengan L berupa matriks segitiga bawah.",
        "purpose": "Digunakan untuk menyelesaikan sistem linear dan dalam komputasi ilmiah, optimasi, serta metode numerik.",
        "conditions": ["Matriks harus persegi dan simetris.", "Matriks harus definit positif untuk Cholesky real standar.", "Diagonal L bernilai positif."],
        "formula": r"A=LL^T",
        "example": "A = [[4, 2], [2, 3]] memiliki L = [[2, 0], [1, √2]].",
        "steps": ["Periksa apakah A simetris.", "Hitung elemen diagonal L dengan akar kuadrat.", "Hitung elemen di bawah diagonal menggunakan nilai yang telah diperoleh.", "Ulangi sampai L lengkap.", "Verifikasi L × Lᵀ = A."],
        "mistakes": "Mencoba Cholesky pada matriks tidak simetris atau tidak definit positif.",
        "check": "Perkalian L × Lᵀ harus menghasilkan kembali A."
    }
}

def render_lesson(name):
    data = LESSONS[name]
    st.subheader(f"Materi: {name}")
    st.markdown("#### 1. Pengertian")
    st.write(data["definition"])
    st.markdown("#### 2. Tujuan dan kegunaan")
    st.write(data["purpose"])
    st.markdown("#### 3. Syarat penggunaan")
    for item in data["conditions"]:
        st.markdown(f"- {item}")
    st.markdown("#### 4. Rumus utama")
    st.latex(data["formula"])
    st.markdown("#### 5. Contoh konsep")
    st.info(data["example"])
    with st.expander("6. Urutan pengerjaan", expanded=False):
        for i, step in enumerate(data["steps"], 1):
            st.markdown(f"**Langkah {i}.** {step}")
    with st.expander("7. Kesalahan yang sering terjadi"):
        st.warning(data["mistakes"])
    with st.expander("8. Cara memeriksa hasil"):
        st.success(data["check"])

# ----------------------------- ALGORITMA RREF -----------------------------
def rref_steps(A, tol=TOL):
    """Gauss-Jordan dengan partial pivoting; simpan matriks setelah tiap operasi."""
    M = np.array(A, dtype=float).copy()
    rows, cols = M.shape
    pivot_row = 0
    logs = []

    def record(description):
        snapshot = clean_matrix(M, tol)
        logs.append((description, snapshot))

    for col in range(cols):
        if pivot_row >= rows:
            break

        candidate = pivot_row + int(np.argmax(np.abs(M[pivot_row:, col])))
        if abs(M[candidate, col]) <= tol:
            continue

        if candidate != pivot_row:
            M[[pivot_row, candidate]] = M[[candidate, pivot_row]]
            record(
                f"Tukar R{pivot_row+1} dengan R{candidate+1}. "
                "Pivot dipindahkan ke baris aktif agar proses eliminasi dapat dilakukan."
            )

        pivot = M[pivot_row, col]
        if not np.isclose(pivot, 1.0, atol=tol):
            M[pivot_row, :] = M[pivot_row, :] / pivot
            record(
                f"Bagi seluruh elemen R{pivot_row+1} dengan {fmt(pivot)}. "
                f"Tujuannya membuat pivot pada kolom {col+1} bernilai 1."
            )

        for r in range(rows):
            if r == pivot_row:
                continue
            factor = M[r, col]
            if abs(factor) > tol:
                M[r, :] = M[r, :] - factor * M[pivot_row, :]
                record(
                    f"R{r+1} ← R{r+1} − ({fmt(factor)})R{pivot_row+1}. "
                    f"Operasi ini membuat elemen kolom {col+1} pada R{r+1} menjadi 0."
                )

        pivot_row += 1

    M = clean_matrix(M, tol)
    return M, logs, pivot_row

def pivot_columns(R, tol=TOL):
    pivots = []
    for i in range(R.shape[0]):
        nz = np.where(np.abs(R[i]) > tol)[0]
        if len(nz):
            pivots.append(int(nz[0]))
    return pivots

def explain_augmented_rref(R, n_vars, tol=TOL):
    """Interpretasi matriks augmented [koefisien | konstanta]."""
    coefficient_part = R[:, :n_vars]
    rhs = R[:, n_vars]
    inconsistent = False
    for i in range(R.shape[0]):
        if np.all(np.abs(coefficient_part[i]) <= tol) and abs(rhs[i]) > tol:
            inconsistent = True
            break
    if inconsistent:
        return "Tidak ada solusi", "Ditemukan baris [0 0 ... 0 | c] dengan c bukan nol. Artinya persamaan menyatakan 0 = c, sehingga sistem tidak konsisten."

    pivots = pivot_columns(coefficient_part, tol)
    variable_pivots = [p for p in pivots if p < n_vars]
    if len(variable_pivots) == n_vars:
        values = {}
        for i in range(R.shape[0]):
            nz = np.where(np.abs(coefficient_part[i]) > tol)[0]
            if len(nz) == 1:
                values[int(nz[0])] = rhs[i]
        if len(values) == n_vars:
            solution = ", ".join(f"x{i+1} = {fmt(values[i])}" for i in range(n_vars))
            return "Solusi tunggal", f"Setiap variabel memiliki pivot. Hasil penyelesaian: {solution}."
        return "Solusi tunggal", "Setiap variabel memiliki pivot, sehingga sistem mempunyai solusi tunggal. Baca nilai variabel dari bentuk RREF."
    free = [i for i in range(n_vars) if i not in variable_pivots]
    free_names = ", ".join(f"x{i+1}" for i in free)
    return "Tak hingga banyak solusi", f"Ada variabel bebas ({free_names}). Sistem konsisten tetapi tidak semua variabel memiliki pivot, sehingga terdapat tak hingga banyak solusi."

# ----------------------------- FAKTORISASI -----------------------------
def doolittle(A, tol=TOL):
    A = np.asarray(A, dtype=float)
    n, m = A.shape
    if n != m:
        raise ValueError("Doolittle memerlukan matriks persegi.")
    L = np.eye(n)
    U = np.zeros((n, n))
    logs = []
    for i in range(n):
        for j in range(i, n):
            total = sum(L[i, k] * U[k, j] for k in range(i))
            U[i, j] = A[i, j] - total
            logs.append(f"U[{i+1},{j+1}] = {fmt(A[i,j])} − ({fmt(total)}) = {fmt(U[i,j])}")
        if abs(U[i, i]) < tol:
            raise ValueError("Pivot U nol atau terlalu kecil. Metode Doolittle tanpa pivoting tidak dapat dilanjutkan.")
        for j in range(i + 1, n):
            total = sum(L[j, k] * U[k, i] for k in range(i))
            L[j, i] = (A[j, i] - total) / U[i, i]
            logs.append(f"L[{j+1},{i+1}] = ({fmt(A[j,i])} − ({fmt(total)})) / {fmt(U[i,i])} = {fmt(L[j,i])}")
    return L, U, logs

def crout(A, tol=TOL):
    A = np.asarray(A, dtype=float)
    n, m = A.shape
    if n != m:
        raise ValueError("Crout memerlukan matriks persegi.")
    L = np.zeros((n, n))
    U = np.eye(n)
    logs = []
    for j in range(n):
        for i in range(j, n):
            total = sum(L[i, k] * U[k, j] for k in range(j))
            L[i, j] = A[i, j] - total
            logs.append(f"L[{i+1},{j+1}] = {fmt(A[i,j])} − ({fmt(total)}) = {fmt(L[i,j])}")
        if abs(L[j, j]) < tol:
            raise ValueError("Pivot L nol atau terlalu kecil. Metode Crout tanpa pivoting tidak dapat dilanjutkan.")
        for i in range(j + 1, n):
            total = sum(L[j, k] * U[k, i] for k in range(j))
            U[j, i] = (A[j, i] - total) / L[j, j]
            logs.append(f"U[{j+1},{i+1}] = ({fmt(A[j,i])} − ({fmt(total)})) / {fmt(L[j,j])} = {fmt(U[j,i])}")
    return L, U, logs

def cholesky(A, tol=TOL):
    A = np.asarray(A, dtype=float)
    n, m = A.shape
    if n != m:
        raise ValueError("Cholesky memerlukan matriks persegi.")
    if not np.allclose(A, A.T, atol=tol, rtol=tol):
        raise ValueError("Matriks tidak simetris. Cholesky mensyaratkan A = Aᵀ.")
    L = np.zeros((n, n))
    logs = []
    for i in range(n):
        total = sum(L[i, k] ** 2 for k in range(i))
        residual = A[i, i] - total
        if residual <= tol:
            raise ValueError("Matriks tidak definit positif; nilai diagonal yang harus diakarkan tidak positif.")
        L[i, i] = math.sqrt(residual)
        logs.append(f"L[{i+1},{i+1}] = √({fmt(A[i,i])} − {fmt(total)}) = {fmt(L[i,i])}")
        for j in range(i + 1, n):
            cross = sum(L[j, k] * L[i, k] for k in range(i))
            L[j, i] = (A[j, i] - cross) / L[i, i]
            logs.append(f"L[{j+1},{i+1}] = ({fmt(A[j,i])} − {fmt(cross)}) / {fmt(L[i,i])} = {fmt(L[j,i])}")
    return L, logs

# ----------------------------- NAVIGASI -----------------------------
st.sidebar.markdown("## 🧮 MatrixLab")
st.sidebar.caption("Belajar • Berlatih • Memeriksa")
page = st.sidebar.radio(
    "Menu utama",
    [
        "Beranda",
        "Dasar Matriks",
        "Materi & Operasi",
        "Metode RREF",
        "Dekomposisi LU",
        "Metode Cholesky",
        "Latihan Mandiri",
        "Evaluasi"
    ]
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Tujuan MatrixLab**")
st.sidebar.caption("Membantu pengguna memahami proses, bukan hanya menyalin jawaban.")
st.sidebar.markdown("---")
st.sidebar.caption("MatrixLab Final • Versi 2.0")

# ----------------------------- BERANDA -----------------------------
if page == "Beranda":
    hero("Interactive Matrix Learning Platform", "MatrixLab", "Media pembelajaran matriks untuk memahami konsep, mencoba metode, berlatih mandiri, dan memeriksa hasil.")
    st.markdown("### Selamat datang di ruang belajar matriks")
    st.write(
        "MatrixLab tidak dirancang hanya untuk memberikan jawaban. Pengguna diarahkan untuk "
        "mempelajari konsep terlebih dahulu, memahami contoh, mengerjakan latihan, kemudian "
        "menggunakan kalkulator sebagai alat pemeriksaan."
    )
    c1, c2, c3, c4 = st.columns(4)
    for col, (label, value) in zip(
        [c1, c2, c3, c4],
        [("Materi", "12 topik"), ("Metode", "RREF, LU, Cholesky"), ("Latihan", "Mandiri"), ("Fokus", "Pemahaman")]
    ):
        with col:
            metric_card(label, value)
    st.markdown("### Alur belajar yang disarankan")
    flow = [
        ("01", "Pelajari materi", "Baca pengertian, tujuan, syarat, dan rumus."),
        ("02", "Pahami contoh", "Ikuti urutan penyelesaian dan alasan setiap langkah."),
        ("03", "Kerjakan sendiri", "Coba latihan tanpa membuka pembahasan."),
        ("04", "Periksa jawaban", "Gunakan kalkulator untuk membandingkan hasil."),
        ("05", "Evaluasi", "Ketahui bagian materi yang masih perlu dipelajari.")
    ]
    for number, title, desc in flow:
        st.markdown(
            f'<div class="step-card"><b style="color:#42d9ff">{number}</b> &nbsp; <b>{title}</b><br>'
            f'<span style="color:#a9c0d8">{desc}</span></div>',
            unsafe_allow_html=True
        )
    st.info("Saran: mulai dari menu Dasar Matriks, lalu pelajari operasi dasar sebelum mempelajari RREF dan dekomposisi matriks.")

# ----------------------------- DASAR MATRIKS -----------------------------
elif page == "Dasar Matriks":
    hero("Fondasi aljabar linear", "Dasar-Dasar Matriks", "Kenali notasi, ukuran, jenis, dan sifat matriks sebelum mempelajari metode perhitungan.")
    st.subheader("Pengertian matriks")
    st.write("Matriks adalah susunan bilangan atau elemen yang diatur dalam baris dan kolom serta ditulis di dalam tanda kurung. Matriks digunakan untuk menyajikan data dan menyelesaikan berbagai persoalan matematika maupun teknik.")
    st.latex(r"A_{m\times n}=\begin{bmatrix}a_{11}&a_{12}&\cdots&a_{1n}\\a_{21}&a_{22}&\cdots&a_{2n}\\\vdots&\vdots&\ddots&\vdots\\a_{m1}&a_{m2}&\cdots&a_{mn}\end{bmatrix}")
    st.markdown("- `m` menyatakan jumlah baris.\n- `n` menyatakan jumlah kolom.\n- `aᵢⱼ` menyatakan elemen pada baris ke-i dan kolom ke-j.")
    st.subheader("Jenis-jenis matriks")
    matrix_types = {
        "Matriks baris": "Matriks yang hanya memiliki satu baris, misalnya [1 2 3].",
        "Matriks kolom": "Matriks yang hanya memiliki satu kolom, misalnya [[1], [2], [3]].",
        "Matriks persegi": "Matriks yang jumlah barisnya sama dengan jumlah kolom.",
        "Matriks nol": "Matriks yang semua elemennya bernilai nol.",
        "Matriks identitas": "Matriks persegi dengan diagonal utama bernilai 1 dan elemen lain bernilai 0.",
        "Matriks diagonal": "Matriks persegi dengan semua elemen di luar diagonal utama bernilai nol.",
        "Matriks simetris": "Matriks yang memenuhi A = Aᵀ."
    }
    for title, desc in matrix_types.items():
        with st.expander(title):
            st.write(desc)
    st.subheader("Coba mengenali ukuran matriks")
    st.caption("MatrixLab mendukung dimensi hingga 1000 × 1000. Untuk matriks besar, gunakan berkas CSV agar browser tetap ringan.")
    c1, c2 = st.columns(2)
    with c1:
        m = st.number_input("Jumlah baris", 1, 1000, 2, key="basic_m")
    with c2:
        n = st.number_input("Jumlah kolom", 1, 1000, 3, key="basic_n")
    metric_card("Jumlah elemen", int(m*n))
    st.caption("Contoh penerapan di bidang teknik mesin: matriks dapat menyimpan koefisien persamaan, data pengukuran, transformasi koordinat, dan komponen gaya.")
    st.info("Batas ukuran masukan: 1000 × 1000 elemen. RREF, invers, determinan, dan faktorisasi pada ukuran sangat besar dapat membutuhkan waktu komputasi serta memori tinggi.")

# ----------------------------- MATERI & OPERASI -----------------------------
elif page == "Materi & Operasi":
    hero("Belajar sambil mencoba", "Materi dan Operasi Matriks", "Pelajari konsep terlebih dahulu, lalu gunakan kalkulator untuk memeriksa perhitungan.")
    topic = st.selectbox("Pilih materi", ["Penjumlahan", "Pengurangan", "Perkalian", "Transpose", "Determinan", "Invers", "Rank", "Trace"])
    render_lesson(topic)
    st.markdown("---")
    st.subheader("Kalkulator pemeriksaan")
    st.caption("Masukkan matriks yang sudah kamu kerjakan. Sistem akan menghitung hasil sebagai pembanding.")
    rA = st.number_input("Jumlah baris A", 1, 1000, 2, key="op_rA")
    cA = st.number_input("Jumlah kolom A", 1, 1000, 2, key="op_cA")
    try:
        A = matrix_input("Matriks A", "opA", rA, cA)
        B = None
        if topic in ["Penjumlahan", "Pengurangan", "Perkalian"]:
            rB = st.number_input("Jumlah baris B", 1, 1000, 2, key="op_rB")
            cB = st.number_input("Jumlah kolom B", 1, 1000, 2, key="op_cB")
            B = matrix_input("Matriks B", "opB", rB, cB)
        if st.button("Periksa hasil perhitungan", type="primary", key="op_calculate"):
            if topic == "Penjumlahan":
                if A.shape != B.shape:
                    raise ValueError("Ukuran A dan B harus sama untuk penjumlahan.")
                show_matrix("Hasil A + B", A + B)
                st.write("Alasan: setiap elemen dijumlahkan dengan elemen yang menempati posisi sama.")
            elif topic == "Pengurangan":
                if A.shape != B.shape:
                    raise ValueError("Ukuran A dan B harus sama untuk pengurangan.")
                show_matrix("Hasil A − B", A - B)
                st.write("Alasan: setiap elemen B dikurangkan dari elemen A pada posisi yang sama.")
            elif topic == "Perkalian":
                if A.shape[1] != B.shape[0]:
                    raise ValueError("Jumlah kolom A harus sama dengan jumlah baris B.")
                show_matrix("Hasil A × B", A @ B)
                st.write(f"Ukuran hasil adalah {A.shape[0]} × {B.shape[1]}. Setiap elemen diperoleh dari perkalian titik satu baris A dan satu kolom B.")
            elif topic == "Transpose":
                show_matrix("Hasil Aᵀ", A.T)
                st.write(f"Ukuran berubah dari {A.shape[0]} × {A.shape[1]} menjadi {A.shape[1]} × {A.shape[0]}. Nilai elemen tetap, hanya posisinya yang berubah.")
            elif topic == "Determinan":
                verify_square(A)
                d = np.linalg.det(A)
                st.metric("Determinan A", fmt(d, 9))
                st.write("Jika determinan sama dengan nol, matriks singular dan tidak mempunyai invers.")
            elif topic == "Invers":
                verify_square(A)
                d = np.linalg.det(A)
                if abs(d) < TOL:
                    raise ValueError("Determinan nol atau sangat kecil. Matriks tidak memiliki invers.")
                inv = np.linalg.inv(A)
                show_matrix("Invers A⁻¹", inv)
                show_matrix("Pemeriksaan A × A⁻¹", A @ inv)
                st.write("Hasil perkalian di atas seharusnya mendekati matriks identitas.")
            elif topic == "Rank":
                R, _, piv = rref_steps(A)
                show_matrix("RREF matriks A", R)
                st.metric("Rank matriks", len(pivot_columns(R)))
                st.write("Rank diperoleh dengan menghitung jumlah pivot pada bentuk RREF.")
            elif topic == "Trace":
                verify_square(A)
                st.metric("Trace matriks", fmt(np.trace(A)))
                st.write("Trace diperoleh dengan menjumlahkan elemen diagonal utama.")
    except Exception as e:
        st.error(str(e))

# ----------------------------- RREF KHUSUS -----------------------------
elif page == "Metode RREF":
    hero("Metode khusus", "RREF — Reduced Row Echelon Form", "Pelajari teori, lihat operasi baris elementer, dan gunakan RREF untuk menganalisis sistem persamaan linear.")
    render_lesson("RREF")
    st.markdown("---")
    st.subheader("A. RREF untuk matriks biasa")
    st.write("Gunakan bagian ini untuk mencari bentuk eselon baris tereduksi dan rank suatu matriks.")
    try:
        r = st.number_input("Jumlah baris matriks", 1, 1000, 3, key="rref_r")
        c = st.number_input("Jumlah kolom matriks", 1, 1000, 3, key="rref_c")
        A = matrix_input("Matriks A", "rref_matrix", r, c)
        auto = st.checkbox("Aktifkan animasi langkah otomatis", value=False, key="rref_auto")
        speed = st.slider("Kecepatan animasi", 0.15, 1.2, 0.45, 0.05, key="rref_speed") if auto else 0.45
        show_all = st.checkbox("Tampilkan seluruh langkah setelah proses", value=True, key="rref_show")
        if st.button("Hitung RREF matriks", type="primary", key="rref_go"):
            R, logs, _ = rref_steps(A)
            st.markdown("#### Proses operasi baris")
            if len(logs) == 0:
                st.info("Matriks sudah berada dalam bentuk RREF.")
            elif auto:
                display = st.empty()
                progress = st.progress(0, text="Menjalankan eliminasi Gauss-Jordan…")
                for i, (desc, snap) in enumerate(logs, 1):
                    with display.container():
                        st.markdown(f'<div class="step-card"><b>Langkah {i}/{len(logs)}</b><br>{desc}</div>', unsafe_allow_html=True)
                        show_matrix("Matriks setelah operasi", snap)
                    progress.progress(i / len(logs), text=f"Memproses langkah {i} dari {len(logs)}")
                    time.sleep(speed)
            elif show_all:
                for i, (desc, snap) in enumerate(logs, 1):
                    with st.expander(f"Langkah {i}: {desc}", expanded=(i == 1)):
                        show_matrix("Matriks setelah operasi", snap)
            else:
                st.info(f"Proses terdiri dari {len(logs)} operasi baris elementer. Aktifkan pilihan tampilkan seluruh langkah untuk melihat rinciannya.")
            st.markdown("#### Hasil akhir")
            show_matrix("Bentuk RREF", R)
            rank_value = len(pivot_columns(R))
            st.metric("Rank matriks", rank_value)
            st.success("Pemeriksaan: setiap pivot bernilai 1 dan menjadi satu-satunya elemen bukan nol pada kolom pivot.")
    except Exception as e:
        st.error(str(e))

    st.markdown("---")
    st.subheader("B. RREF untuk menyelesaikan SPL")
    st.write("Masukkan matriks augmented [A | b]. Kolom terakhir adalah konstanta pada ruas kanan.")
    try:
        sr = st.number_input("Jumlah persamaan", 1, 1000, 3, key="spl_r")
        nv = st.number_input("Jumlah variabel", 1, 1000, 3, key="spl_n")
        aug = matrix_input(
            "Matriks augmented [A | b]",
            "spl_aug",
            sr,
            nv + 1,
            "Contoh untuk 2x + y = 5 dan x − y = 1, masukkan [[2, 1, 5], [1, -1, 1]]."
        )
        if st.button("Selesaikan SPL dengan RREF", type="primary", key="spl_go"):
            R, logs, _ = rref_steps(aug)
            st.markdown("#### Langkah penyelesaian SPL")
            for i, (desc, snap) in enumerate(logs, 1):
                with st.expander(f"Langkah {i}: {desc}", expanded=(i == 1)):
                    show_matrix("Matriks augmented", snap)
            show_matrix("RREF matriks augmented", R)
            status, explanation = explain_augmented_rref(R, int(nv))
            st.subheader(status)
            st.write(explanation)
            if status == "Solusi tunggal":
                st.success("Setiap variabel mempunyai pivot. Baca nilai variabel dari kolom terakhir pada baris pivot.")
            elif status == "Tak hingga banyak solusi":
                st.info("Sistem mempunyai variabel bebas. Nyatakan variabel bebas sebagai parameter untuk menuliskan seluruh solusi.")
            else:
                st.error("Sistem tidak konsisten dan tidak mempunyai solusi.")
    except Exception as e:
        st.error(str(e))

# ----------------------------- LU -----------------------------
elif page == "Dekomposisi LU":
    hero("Faktorisasi matriks", "Doolittle dan Crout", "Pelajari dua cara memfaktorkan matriks A menjadi hasil kali matriks segitiga bawah L dan segitiga atas U.")
    method = st.radio("Pilih metode", ["Doolittle", "Crout"], horizontal=True)
    render_lesson(method)
    st.markdown("---")
    st.subheader("Kalkulator pemeriksaan LU")
    st.caption("Versi ini menggunakan algoritma tanpa pivoting. Jika pivot nol atau sangat kecil, aplikasi akan memberi peringatan.")
    n = st.number_input("Ordo matriks persegi", 2, 1000, 3, key="lu_order")
    try:
        A = matrix_input("Matriks A", "lu_input", n, n)
        if st.button("Hitung faktorisasi LU", type="primary", key="lu_go"):
            if method == "Doolittle":
                L, U, logs = doolittle(A)
            else:
                L, U, logs = crout(A)
            c1, c2 = st.columns(2)
            with c1:
                show_matrix("Matriks L", L)
            with c2:
                show_matrix("Matriks U", U)
            with st.expander("Lihat perhitungan setiap elemen", expanded=True):
                for i, line in enumerate(logs, 1):
                    st.markdown(f"**{i}.** {line}")
            show_matrix("Pemeriksaan L × U", L @ U)
            error = float(np.max(np.abs(A - L @ U)))
            st.success(f"Faktorisasi berhasil. Galat maksimum |A − LU| = {error:.3e}.")
    except Exception as e:
        st.error(str(e))

# ----------------------------- CHOLESKY -----------------------------
elif page == "Metode Cholesky":
    hero("Faktorisasi matriks", "Metode Cholesky", "Pelajari faktorisasi A = LLᵀ dan syarat matriks yang dapat diproses.")
    render_lesson("Cholesky")
    st.markdown("---")
    st.subheader("Kalkulator pemeriksaan Cholesky")
    n = st.number_input("Ordo matriks", 2, 1000, 3, key="chol_order")
    try:
        A = matrix_input("Matriks A", "chol_input", n, n, "Contoh matriks simetris definit positif: [[4, 2], [2, 3]].")
        if st.button("Hitung Cholesky", type="primary", key="chol_go"):
            L, logs = cholesky(A)
            show_matrix("Matriks L", L)
            with st.expander("Lihat perhitungan setiap elemen", expanded=True):
                for i, line in enumerate(logs, 1):
                    st.markdown(f"**{i}.** {line}")
            show_matrix("Pemeriksaan L × Lᵀ", L @ L.T)
            error = float(np.max(np.abs(A - L @ L.T)))
            st.success(f"Faktorisasi berhasil. Galat maksimum = {error:.3e}.")
    except Exception as e:
        st.error(str(e))

# ----------------------------- LATIHAN -----------------------------
elif page == "Latihan Mandiri":
    hero("Belajar aktif", "Latihan Mandiri", "Kerjakan terlebih dahulu. Sistem baru menampilkan pembahasan setelah kamu mengirim jawaban.")
    topic = st.selectbox("Pilih latihan", ["Penjumlahan", "Determinan 2×2", "Perkalian Matriks", "Rank/RREF", "Transpose"])
    questions = {
        "Penjumlahan": {
            "question": "Diberikan A = [[2, 1], [3, 4]] dan B = [[5, 2], [1, 6]]. Tentukan elemen baris kedua kolom pertama dari A + B.",
            "answer": 4,
            "explanation": "Elemen baris kedua kolom pertama adalah 3 + 1 = 4."
        },
        "Determinan 2×2": {
            "question": "Diberikan A = [[3, 2], [1, 4]]. Hitung determinan A.",
            "answer": 10,
            "explanation": "det(A) = (3 × 4) − (2 × 1) = 12 − 2 = 10."
        },
        "Perkalian Matriks": {
            "question": "Baris [2, 3] dikalikan kolom [4, 5]. Berapa hasilnya?",
            "answer": 23,
            "explanation": "(2 × 4) + (3 × 5) = 8 + 15 = 23."
        },
        "Rank/RREF": {
            "question": "Diberikan A = [[1, 2], [2, 4]]. Berapa rank matriks A?",
            "answer": 1,
            "explanation": "RREF A adalah [[1, 2], [0, 0]]. Ada satu pivot, sehingga rank = 1."
        },
        "Transpose": {
            "question": "Matriks A berukuran 2 × 3. Berapa jumlah baris matriks Aᵀ?",
            "answer": 3,
            "explanation": "Transpose mengubah ukuran 2 × 3 menjadi 3 × 2, sehingga jumlah barisnya 3."
        }
    }
    q = questions[topic]
    st.markdown("### Soal")
    st.info(q["question"])
    with st.form("practice_form"):
        user_answer = st.number_input("Masukkan jawaban angka", value=0.0, step=1.0)
        submitted = st.form_submit_button("Periksa jawaban")
    if submitted:
        if np.isclose(user_answer, q["answer"]):
            st.success("Benar! Pertahankan cara berpikirmu.")
            st.session_state["practice_correct"] = st.session_state.get("practice_correct", 0) + 1
        else:
            st.error("Jawaban belum tepat. Periksa kembali konsep dan operasi yang digunakan.")
        st.markdown("**Pembahasan:**")
        st.write(q["explanation"])
    st.caption("Tips: tuliskan langkah penyelesaian di buku sebelum memasukkan jawaban. Tujuan latihan adalah melatih proses berpikir, bukan menebak hasil.")

# ----------------------------- EVALUASI -----------------------------
elif page == "Evaluasi":
    hero("Refleksi pembelajaran", "Evaluasi Pemahaman", "Uji pemahaman konsep matriks setelah mempelajari materi dan mencoba latihan.")
    quiz = [
        ("Matriks berukuran 2 × 3 memiliki berapa elemen?", ["5", "6", "8"], "6", "Jumlah elemen = 2 × 3 = 6."),
        ("Syarat perkalian A(m×n) dengan B(p×q) adalah ...", ["m = p", "n = p", "n = q"], "n = p", "Jumlah kolom A harus sama dengan jumlah baris B."),
        ("Jika determinan matriks persegi sama dengan nol, matriks tersebut ...", ["Pasti identitas", "Tidak memiliki invers", "Selalu simetris"], "Tidak memiliki invers", "Matriks dengan determinan nol disebut singular."),
        ("Pada metode Doolittle, diagonal utama L bernilai ...", ["Semua 1", "Semua 0", "Bebas"], "Semua 1", "Ciri Doolittle adalah diagonal utama L bernilai 1."),
        ("Pada RREF, setiap pivot harus ...", ["Bernilai 1 dan satu-satunya bukan nol di kolomnya", "Selalu di kolom pertama", "Bernilai 0"], "Bernilai 1 dan satu-satunya bukan nol di kolomnya", "Pivot bernilai 1 dan elemen lain dalam kolom pivot bernilai nol."),
        ("Syarat utama Cholesky real standar adalah matriks ...", ["Simetris definit positif", "Selalu diagonal", "Tidak persegi"], "Simetris definit positif", "Cholesky real standar memerlukan matriks simetris definit positif.")
    ]
    with st.form("evaluation_form"):
        answers = []
        for i, (question, options, correct, explanation) in enumerate(quiz):
            st.markdown(f"**{i+1}. {question}**")
            answers.append(st.radio("Pilih satu jawaban", options, key=f"eval_{i}", index=None))
        submitted = st.form_submit_button("Kirim evaluasi")
    if submitted:
        score = sum(answer == item[2] for answer, item in zip(answers, quiz))
        percent = score / len(quiz) * 100
        st.metric("Hasil evaluasi", f"{score}/{len(quiz)} benar", f"{percent:.0f}%")
        if score == len(quiz):
            st.success("Sangat baik! Semua jawaban benar.")
        elif score >= 4:
            st.info("Pemahaman sudah cukup baik. Pelajari kembali topik yang masih keliru.")
        else:
            st.warning("Pelajari kembali materi dasar dan coba latihan sebelum mengulang evaluasi.")
        for i, (question, options, correct, explanation) in enumerate(quiz):
            with st.expander(f"Pembahasan soal {i+1}"):
                st.write(f"Jawaban benar: **{correct}**")
                st.write(explanation)

# ----------------------------- FOOTER -----------------------------
st.markdown("---")
st.caption("MatrixLab Final • Media pembelajaran matriks. Hasil numerik menggunakan toleransi komputasi floating-point; periksa kembali langkah dan asumsi metode sebelum digunakan dalam laporan akademik.")
