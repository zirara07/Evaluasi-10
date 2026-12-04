
# ============================================================
# PERSIAPAN
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    silhouette_score,
    mean_absolute_percentage_error
)
from sklearn.cluster import KMeans


# ============================================================
# LOAD DATA
# ============================================================

path = "https://raw.githubusercontent.com/google/yggdrasil-decision-forests/main/yggdrasil_decision_forests/test_data/dataset/abalone.csv"

df_modelling = pd.read_csv(path)

# Pemeriksaan data
print("=== DATA AWAL ===")
print(df_modelling.head())

print("\n=== UKURAN DATA ===")
print(df_modelling.shape)

print("\n=== DESKRIPSI DATA ===")
print(df_modelling.describe())

print("\n=== TIPE DATA ===")
print(df_modelling.dtypes)

print("\n=== MISSING VALUE ===")
print(df_modelling.isna().sum())


# ============================================================
# PREPROCESSING DATA
# ============================================================

# Variabel numerik pada dataset Abalone
kolom_fitur = [
    "LongestShell",
    "Diameter",
    "Height",
    "WholeWeight",
    "ShuckedWeight",
    "VisceraWeight",
    "ShellWeight"
]

# Mengisi missing value dengan rata-rata kolom numerik
for kolom in kolom_fitur + ["Rings"]:
    df_modelling[kolom] = df_modelling[kolom].fillna(
        df_modelling[kolom].mean()
    )

# Mengisi missing value pada variabel kategorik
df_modelling["Type"] = df_modelling["Type"].fillna(
    df_modelling["Type"].mode()[0]
)

print("\n=== MISSING VALUE SETELAH PREPROCESSING ===")
print(df_modelling.isna().sum())


# ============================================================
# ENCODING DATA KATEGORIK
# ============================================================

# Encoding nominal untuk variabel Type
df_modelling["encoding_type"] = LabelEncoder().fit_transform(
    df_modelling["Type"]
)

# Membuat kategori berdasarkan jumlah Rings
# Rings <= 8       : rendah
# Rings 9 sampai 12: sedang
# Rings > 12       : tinggi

df_modelling["kategori_rings"] = pd.cut(
    df_modelling["Rings"],
    bins=[0, 8, 12, np.inf],
    labels=["rendah", "sedang", "tinggi"]
).astype(str)

# Encoding nominal untuk kategori Rings
df_modelling["encoding_kategori"] = LabelEncoder().fit_transform(
    df_modelling["kategori_rings"]
)

# Encoding ordinal untuk kategori Rings
df_modelling[["ordinal_encoding"]] = OrdinalEncoder(
    categories=[["rendah", "sedang", "tinggi"]]
).fit_transform(df_modelling[["kategori_rings"]])

# Pengecekan hasil encoding
print("\n=== HASIL ENCODING ===")

pengecekan_encoding = df_modelling.groupby(
    "kategori_rings"
)[["encoding_kategori", "ordinal_encoding"]].first()

print(pengecekan_encoding)

# Encoding dummies untuk variabel Type dan kategori Rings
df_encoded = pd.get_dummies(
    df_modelling,
    columns=["Type", "kategori_rings"],
    drop_first=True,
    dtype=int
)

print("\n=== DATA SETELAH ENCODING DUMMIES ===")
print(df_encoded.head())


# ============================================================
# KASUS 1: REGRESI LINEAR
# Memprediksi jumlah Rings pada Abalone
# ============================================================

# Variabel prediktor numerik
X_numerik = df_modelling[kolom_fitur]

# Variabel Type dimasukkan menggunakan dummy encoding
X_kategori = pd.get_dummies(
    df_modelling["Type"],
    prefix="Type",
    drop_first=True,
    dtype=int
)

# Menggabungkan prediktor numerik dan kategorik
X = pd.concat([X_numerik, X_kategori], axis=1)

# Variabel target
y = df_modelling["Rings"]

# Nama seluruh variabel prediktor
nama_fitur_regresi = X.columns.tolist()

# Membagi data training dan testing
x_traine, x_test, y_traine, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    train_size=0.8,
    random_state=42
)


# ============================================================
# STANDARDISASI REGRESI
# ============================================================

scaler = StandardScaler()

norm_x_traine = scaler.fit_transform(x_traine)
norm_x_test = scaler.transform(x_test)

print("\n=== HASIL STANDARDISASI REGRESI ===")
print("Mean:", scaler.mean_)
print("Scale:", scaler.scale_)
print("Variance:", scaler.var_)


# ============================================================
# MEMBUAT MODEL REGRESI LINEAR
# ============================================================

# Training model
regresi = LinearRegression()

model_regresi = regresi.fit(
    norm_x_traine,
    y_traine
)

# Mengambil koefisien dan intercept
coef_regresi = model_regresi.coef_
intercept_regresi = model_regresi.intercept_

# Tabel koefisien tiap variabel
tabel_koef = pd.DataFrame({
    "variabel": nama_fitur_regresi,
    "koefisien": coef_regresi
}).sort_values(
    "koefisien",
    key=abs,
    ascending=False
)

print("\n=== KOEFISIEN REGRESI ===")
print(tabel_koef)

print("Intercept:", intercept_regresi)


# ============================================================
# MENCARI NILAI Y DUGA
# ============================================================

y_predict_traine = model_regresi.predict(norm_x_traine)
y_predict_test = model_regresi.predict(norm_x_test)


# ============================================================
# EVALUASI MODEL REGRESI
# ============================================================

r2_traine = r2_score(y_traine, y_predict_traine)
r2_test = r2_score(y_test, y_predict_test)

MSE_metric = mean_squared_error(
    y_test,
    y_predict_test
)

RMSE_test = np.sqrt(MSE_metric)

MAPE_metric = mean_absolute_percentage_error(
    y_test,
    y_predict_test
)

print("\n=== AKURASI MODEL REGRESI ===")
print(f"R2 Training: {r2_traine:.2f}")
print(f"R2 Testing: {r2_test:.2f}")
print(f"Nilai MSE: {MSE_metric:.2f}")
print(f"Nilai RMSE: {RMSE_test:.2f}")
print(f"Nilai MAPE: {MAPE_metric:.2f}")


# ============================================================
# KASUS 2: K-MEANS
# Segmentasi karakteristik fisik Abalone
# ============================================================

# Mengambil tujuh variabel numerik
list_fitur_kmeans = df_modelling[kolom_fitur]

# Membagi data training dan testing
traine_data_kmeans, test_data_kmeans = train_test_split(
    list_fitur_kmeans,
    test_size=0.15,
    train_size=0.85,
    random_state=42
)

print("\n=== JUMLAH DATA K-MEANS ===")
print("Data Training:", len(traine_data_kmeans))
print("Data Testing:", len(test_data_kmeans))


# ============================================================
# STANDARDISASI K-MEANS
# ============================================================

scaler_kmeans = StandardScaler()

scale_traine_kmeans = scaler_kmeans.fit_transform(
    traine_data_kmeans
)

scale_test_kmeans = scaler_kmeans.transform(
    test_data_kmeans
)

print("\n=== HASIL STANDARDISASI K-MEANS ===")
print("Mean:", scaler_kmeans.mean_)
print("Scale:", scaler_kmeans.scale_)
print("Variance:", scaler_kmeans.var_)


# ============================================================
# MENENTUKAN JUMLAH CLUSTER TERBAIK
# ============================================================

k_range = range(2, 11)

inertia_list = []
silhouette_list = []

for k in k_range:

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    model.fit(scale_traine_kmeans)

    inertia_list.append(model.inertia_)

    silhouette_list.append(
        silhouette_score(
            scale_traine_kmeans,
            model.labels_
        )
    )


# ============================================================
# PLOT ELBOW DAN SILHOUETTE
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Grafik Elbow
axes[0].plot(
    k_range,
    inertia_list,
    marker="o"
)

axes[0].set_title("Elbow Method - Abalone Dataset")
axes[0].set_xlabel("Jumlah Cluster (k)")
axes[0].set_ylabel("Inertia")

# Grafik Silhouette
axes[1].plot(
    k_range,
    silhouette_list,
    marker="o",
    color="orange"
)

axes[1].set_title("Silhouette Score - Abalone Dataset")
axes[1].set_xlabel("Jumlah Cluster (k)")
axes[1].set_ylabel("Silhouette Score")

plt.tight_layout()
plt.show()


# ============================================================
# MEMBUAT MODEL K-MEANS
# ============================================================

# Ganti k_optimal sesuai hasil grafik Elbow dan Silhouette
k_optimal = 3

kmeans_model = KMeans(
    n_clusters=k_optimal,
    n_init=10,
    random_state=42
)

kmeans_model.fit(scale_traine_kmeans)

# Label cluster data training dan testing
label_traine = kmeans_model.labels_

label_test = kmeans_model.predict(
    scale_test_kmeans
)


# ============================================================
# EVALUASI MODEL K-MEANS
# ============================================================

sil_traine = silhouette_score(
    scale_traine_kmeans,
    label_traine
)

sil_test = silhouette_score(
    scale_test_kmeans,
    label_test
)

print("\n=== EVALUASI MODEL K-MEANS ===")
print(f"Nilai Silhouette Score Training: {sil_traine:.2f}")
print(f"Nilai Silhouette Score Testing: {sil_test:.2f}")


# ============================================================
# INTERPRETASI CLUSTER
# ============================================================

# Hasil cluster data training
hasil_traine_kmeans = traine_data_kmeans.copy()

hasil_traine_kmeans["cluster_kmeans"] = label_traine

# Menambahkan Rings dan Type sesuai indeks data
hasil_traine_kmeans["Rings"] = df_modelling.loc[
    hasil_traine_kmeans.index,
    "Rings"
]

hasil_traine_kmeans["Type"] = df_modelling.loc[
    hasil_traine_kmeans.index,
    "Type"
]

hasil_traine_kmeans["kategori_rings"] = df_modelling.loc[
    hasil_traine_kmeans.index,
    "kategori_rings"
]

# Rata-rata karakteristik setiap cluster
inter_cluster_kmeans = hasil_traine_kmeans.groupby(
    "cluster_kmeans"
)[kolom_fitur + ["Rings"]].mean().round(2)

# Menambahkan jumlah anggota setiap cluster
inter_cluster_kmeans["jumlah"] = (
    hasil_traine_kmeans["cluster_kmeans"]
    .value_counts()
    .sort_index()
)

print("\n=== KARAKTERISTIK SETIAP CLUSTER ===")
print(inter_cluster_kmeans)


# ============================================================
# TABULASI SILANG CLUSTER DAN KATEGORI RINGS
# ============================================================

pivot_inter_cluster_kmeans = pd.crosstab(
    hasil_traine_kmeans["cluster_kmeans"],
    hasil_traine_kmeans["kategori_rings"]
)

print("\n=== TABULASI CLUSTER DAN KATEGORI RINGS ===")
print(pivot_inter_cluster_kmeans)


# ============================================================
# TABULASI SILANG CLUSTER DAN TYPE
# ============================================================

pivot_type = pd.crosstab(
    hasil_traine_kmeans["cluster_kmeans"],
    hasil_traine_kmeans["Type"]
)

print("\n=== TABULASI CLUSTER DAN TYPE ABALONE ===")
print(pivot_type)
