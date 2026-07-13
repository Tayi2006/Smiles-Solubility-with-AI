"""
Pipeline completo de analisis y prediccion de solubilidad acuosa
Dataset: curated-solubility-dataset.csv (basado en AqSolDB)

Autor: Pipeline generado para proyecto academico de quimica computacional
"""

import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.manifold import TSNE
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 130

import os
FIG = "./figures"
RES = "./results"
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
results = {}

# ------------------------------------------------------------------
# A. CARGA DEL DATASET
# ------------------------------------------------------------------
df = pd.read_csv("curated-solubility-dataset.csv")  # coloca el CSV en el mismo directorio que este script

results["shape"] = df.shape
results["columns"] = list(df.columns)
results["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}

# ------------------------------------------------------------------
# B. CLASIFICACION DE VARIABLES
# ------------------------------------------------------------------
target = "Solubility"
id_text_cols = ["ID", "Name", "InChI", "InChIKey", "SMILES"]
categorical_cols = ["Group"]
numeric_predictors = [
    "MolWt", "MolLogP", "MolMR", "HeavyAtomCount", "NumHAcceptors",
    "NumHDonors", "NumHeteroatoms", "NumRotatableBonds", "NumValenceElectrons",
    "NumAromaticRings", "NumSaturatedRings", "NumAliphaticRings", "RingCount",
    "TPSA", "LabuteASA", "BalabanJ", "BertzCT"
]
# SD y Ocurrences son metadatos de curacion de AqSolDB, no descriptores estructurales
metadata_cols = ["SD", "Ocurrences"]

# ------------------------------------------------------------------
# C. LIMPIEZA DE DATOS
# ------------------------------------------------------------------
missing = df.isna().sum()
results["missing_values"] = missing[missing > 0].to_dict()
results["n_duplicated_rows"] = int(df.duplicated().duplicated().sum())
results["n_duplicated_inchikey"] = int(df["InChIKey"].duplicated().sum())
results["n_duplicated_smiles"] = int(df["SMILES"].duplicated().sum())

df_clean = df.drop_duplicates(subset=["InChIKey"]).copy()
df_clean = df_clean.dropna(subset=[target] + numeric_predictors)

# Deteccion de outliers (IQR) solo informativa, no se eliminan filas (pueden ser
# moleculas quimicamente validas con propiedades extremas)
outlier_counts = {}
for col in numeric_predictors + [target]:
    q1, q3 = df_clean[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier_counts[col] = int(((df_clean[col] < lower) | (df_clean[col] > upper)).sum())
results["outlier_counts_iqr"] = outlier_counts
results["shape_after_cleaning"] = df_clean.shape
results["group_value_counts"] = df_clean["Group"].value_counts().to_dict()

# ------------------------------------------------------------------
# D. ANALISIS EXPLORATORIO DE DATOS
# ------------------------------------------------------------------
desc = df_clean[numeric_predictors + [target]].describe().T
desc.to_csv(f"{RES}/descriptive_stats.csv")
results["describe_solubility"] = df_clean[target].describe().to_dict()

# Distribucion de Solubility
plt.figure(figsize=(7, 4.5))
sns.histplot(df_clean[target], bins=60, kde=True, color="#3B6FA0")
plt.axvline(df_clean[target].mean(), color="firebrick", ls="--", label=f"Media={df_clean[target].mean():.2f}")
plt.title("Distribucion de Solubilidad Acuosa (LogS)")
plt.xlabel("Solubility (LogS)")
plt.ylabel("Frecuencia")
plt.legend()
plt.tight_layout()
plt.savefig(f"{FIG}/dist_solubility.png")
plt.close()

# Histogramas de descriptores clave
key_desc = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "RingCount", "BertzCT"]
fig, axes = plt.subplots(3, 3, figsize=(13, 10))
for ax, col in zip(axes.flat, key_desc + [target]):
    sns.histplot(df_clean[col], bins=40, ax=ax, color="#4C8C7A")
    ax.set_title(col)
for ax in axes.flat[len(key_desc)+1:]:
    ax.axis("off")
plt.tight_layout()
plt.savefig(f"{FIG}/histograms_descriptors.png")
plt.close()

# Boxplots para outliers
fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, col in zip(axes.flat, key_desc):
    sns.boxplot(y=df_clean[col], ax=ax, color="#E8A33D")
    ax.set_title(col)
plt.tight_layout()
plt.savefig(f"{FIG}/boxplots_descriptors.png")
plt.close()

# Matriz de correlacion
corr = df_clean[numeric_predictors + [target]].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, linewidths=0.3)
plt.title("Matriz de correlacion - descriptores moleculares y Solubility")
plt.tight_layout()
plt.savefig(f"{FIG}/correlation_matrix.png")
plt.close()
results["correlation_with_target"] = corr[target].sort_values(ascending=False).to_dict()

# Dispersion Solubility vs variables clave
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
scatter_vars = ["MolLogP", "MolWt", "TPSA", "NumHDonors", "NumHAcceptors", "RingCount"]
for ax, col in zip(axes.flat, scatter_vars):
    ax.scatter(df_clean[col], df_clean[target], s=4, alpha=0.25, color="#3B6FA0")
    ax.set_xlabel(col)
    ax.set_ylabel("Solubility")
    r = df_clean[[col, target]].corr().iloc[0, 1]
    ax.set_title(f"r = {r:.2f}")
plt.tight_layout()
plt.savefig(f"{FIG}/scatter_vs_solubility.png")
plt.close()

# ------------------------------------------------------------------
# E. PREPARACION DE DATOS PARA MODELOS
# ------------------------------------------------------------------
# Clases de solubilidad por terciles
q1, q2 = df_clean[target].quantile([1/3, 2/3])
def classify(v):
    if v <= q1:
        return "Baja"
    elif v <= q2:
        return "Media"
    else:
        return "Alta"
df_clean["Solubility_Class"] = df_clean[target].apply(classify)
results["quantile_cutoffs"] = {"terc1": float(q1), "terc2": float(q2)}
results["class_balance"] = df_clean["Solubility_Class"].value_counts().to_dict()

# ------------------------------------------------------------------
# F. ONE-HOT ENCODING (Group)
# ------------------------------------------------------------------
ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
group_encoded = ohe.fit_transform(df_clean[categorical_cols])
group_encoded_df = pd.DataFrame(
    group_encoded, columns=ohe.get_feature_names_out(categorical_cols), index=df_clean.index
)

X_full = pd.concat([df_clean[numeric_predictors], group_encoded_df], axis=1)
y_reg = df_clean[target]
y_clf = df_clean["Solubility_Class"]

# ------------------------------------------------------------------
# G. ESCALAMIENTO
# ------------------------------------------------------------------
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_full), columns=X_full.columns, index=X_full.index)

# ====================================================================
# 9. PARTE NO SUPERVISADA
# ====================================================================
X_unsup = X_scaled[numeric_predictors]  # solo descriptores numericos para clustering/tsne

# A. KMeans - busqueda de k
k_range = range(2, 9)
inertia, sil, dbi, chi = [], [], [], []
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_unsup)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X_unsup, labels))
    dbi.append(davies_bouldin_score(X_unsup, labels))
    chi.append(calinski_harabasz_score(X_unsup, labels))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(list(k_range), inertia, "o-", color="#3B6FA0")
axes[0].set_title("Metodo del codo"); axes[0].set_xlabel("k"); axes[0].set_ylabel("Inercia")
axes[1].plot(list(k_range), sil, "o-", color="#4C8C7A")
axes[1].set_title("Silhouette score"); axes[1].set_xlabel("k")
axes[2].plot(list(k_range), dbi, "o-", color="#E8A33D")
axes[2].set_title("Davies-Bouldin (menor=mejor)"); axes[2].set_xlabel("k")
plt.tight_layout()
plt.savefig(f"{FIG}/kmeans_selection.png")
plt.close()

results["kmeans_metrics"] = {
    "k": list(k_range), "inertia": inertia, "silhouette": sil,
    "davies_bouldin": dbi, "calinski_harabasz": chi
}

best_k = list(k_range)[int(np.argmax(sil))]
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df_clean["Cluster"] = km_final.fit_predict(X_unsup)
results["best_k"] = int(best_k)
results["cluster_profile"] = df_clean.groupby("Cluster")[numeric_predictors + [target]].mean().round(2).to_dict()
results["cluster_sizes"] = df_clean["Cluster"].value_counts().to_dict()

# B. t-SNE
tsne = TSNE(n_components=2, random_state=42, perplexity=30, init="pca")
tsne_coords = tsne.fit_transform(X_unsup.sample(n=min(3000, len(X_unsup)), random_state=42))
sample_idx = X_unsup.sample(n=min(3000, len(X_unsup)), random_state=42).index

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
sc0 = axes[0].scatter(tsne_coords[:, 0], tsne_coords[:, 1],
                       c=df_clean.loc[sample_idx, target], cmap="coolwarm", s=8)
axes[0].set_title("t-SNE coloreado por Solubility")
plt.colorbar(sc0, ax=axes[0])

clusters_sample = df_clean.loc[sample_idx, "Cluster"]
sc1 = axes[1].scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=clusters_sample, cmap="tab10", s=8)
axes[1].set_title("t-SNE coloreado por Cluster KMeans")

group_sample = df_clean.loc[sample_idx, "Group"].astype("category").cat.codes
sc2 = axes[2].scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=group_sample, cmap="tab10", s=8)
axes[2].set_title("t-SNE coloreado por Group")
plt.tight_layout()
plt.savefig(f"{FIG}/tsne_visualization.png")
plt.close()

# ====================================================================
# 10. REGRESION SUPERVISADA
# ====================================================================
Xtr, Xte, ytr, yte = train_test_split(X_scaled, y_reg, test_size=0.2, random_state=42)

reg_models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "SVR": SVR(kernel="rbf", C=10),
    "KNN Regressor": KNeighborsRegressor(n_neighbors=7),
}

reg_results = {}
reg_preds = {}
for name, model in reg_models.items():
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    reg_preds[name] = pred
    reg_results[name] = {
        "MAE": mean_absolute_error(yte, pred),
        "MSE": mean_squared_error(yte, pred),
        "RMSE": mean_squared_error(yte, pred) ** 0.5,
        "R2": r2_score(yte, pred),
    }

reg_df = pd.DataFrame(reg_results).T.sort_values("R2", ascending=False)
reg_df.to_csv(f"{RES}/regression_comparison.csv")
results["regression_results"] = reg_df.round(4).to_dict(orient="index")
best_reg_name = reg_df.index[0]

# grafico predicho vs real para el mejor modelo
plt.figure(figsize=(6, 6))
plt.scatter(yte, reg_preds[best_reg_name], s=8, alpha=0.3, color="#3B6FA0")
lims = [yte.min(), yte.max()]
plt.plot(lims, lims, "r--")
plt.xlabel("Solubility real")
plt.ylabel("Solubility predicha")
plt.title(f"Real vs Predicho - {best_reg_name}")
plt.tight_layout()
plt.savefig(f"{FIG}/regression_pred_vs_real.png")
plt.close()

# comparacion de modelos (barras R2)
plt.figure(figsize=(7, 4.5))
sns.barplot(x=reg_df["R2"], y=reg_df.index, palette="Blues_d")
plt.title("Comparacion de modelos de regresion (R2)")
plt.xlabel("R2")
plt.tight_layout()
plt.savefig(f"{FIG}/regression_r2_comparison.png")
plt.close()

# Importancia de variables (Random Forest)
rf_reg = reg_models["Random Forest"]
importances = pd.Series(rf_reg.feature_importances_, index=X_scaled.columns).sort_values(ascending=False)
results["rf_feature_importance"] = importances.head(15).round(4).to_dict()

plt.figure(figsize=(7, 6))
importances.head(15).sort_values().plot(kind="barh", color="#4C8C7A")
plt.title("Importancia de variables - Random Forest (Regresion)")
plt.tight_layout()
plt.savefig(f"{FIG}/feature_importance_regression.png")
plt.close()

# Coeficientes de regresion lineal (variables estandarizadas -> comparables)
lin = reg_models["Linear Regression"]
coefs = pd.Series(lin.coef_, index=X_scaled.columns).sort_values(key=abs, ascending=False)
results["linear_coefficients"] = coefs.head(15).round(3).to_dict()

# ====================================================================
# 11. CLASIFICACION SUPERVISADA
# ====================================================================
Xtr_c, Xte_c, ytr_c, yte_c = train_test_split(X_scaled, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

clf_models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "SVM": SVC(kernel="rbf", C=10),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

clf_results = {}
clf_reports = {}
for name, model in clf_models.items():
    model.fit(Xtr_c, ytr_c)
    pred = model.predict(Xte_c)
    clf_results[name] = {
        "Accuracy": accuracy_score(yte_c, pred),
        "Precision": precision_score(yte_c, pred, average="macro"),
        "Recall": recall_score(yte_c, pred, average="macro"),
        "F1": f1_score(yte_c, pred, average="macro"),
    }
    clf_reports[name] = classification_report(yte_c, pred, output_dict=True)

clf_df = pd.DataFrame(clf_results).T.sort_values("F1", ascending=False)
clf_df.to_csv(f"{RES}/classification_comparison.csv")
results["classification_results"] = clf_df.round(4).to_dict(orient="index")
best_clf_name = clf_df.index[0]

# matriz de confusion del mejor clasificador
best_clf = clf_models[best_clf_name]
pred_best = best_clf.predict(Xte_c)
cm = confusion_matrix(yte_c, pred_best, labels=["Baja", "Media", "Alta"])
plt.figure(figsize=(5.5, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Baja", "Media", "Alta"], yticklabels=["Baja", "Media", "Alta"])
plt.xlabel("Prediccion"); plt.ylabel("Real")
plt.title(f"Matriz de confusion - {best_clf_name}")
plt.tight_layout()
plt.savefig(f"{FIG}/confusion_matrix_best.png")
plt.close()

plt.figure(figsize=(7, 4.5))
sns.barplot(x=clf_df["F1"], y=clf_df.index, palette="Greens_d")
plt.title("Comparacion de modelos de clasificacion (F1-macro)")
plt.xlabel("F1-score (macro)")
plt.tight_layout()
plt.savefig(f"{FIG}/classification_f1_comparison.png")
plt.close()

results["best_regression_model"] = best_reg_name
results["best_classification_model"] = best_clf_name
results["n_final_dataset"] = int(len(df_clean))

# ====================================================================
# 12. SVM - EL TRUCO DEL KERNEL (KERNEL TRICK)
# ====================================================================
# Objetivo: mostrar de forma didactica por que SVM con kernel RBF puede
# separar clases que NO son separables con una linea recta en 2D, al
# proyectarlas (implicitamente) a una dimension adicional donde SI son
# separables con un plano. Se hacen dos versiones:
#   A. Ejemplo sintetico clasico (circulos concentricos) con mapeo
#      explicito phi(x1,x2) = (x1, x2, x1^2+x2^2), que es exactamente
#      linealmente separable en 3D.
#   B. El mismo concepto aplicado a dos descriptores quimicos reales
#      (MolLogP y TPSA) para clasificar solubilidad Alta vs Baja.
from sklearn.datasets import make_circles
from sklearn.svm import LinearSVC

kernel_trick = {}

def summarize_2d_grid(model, x_range, y_range, steps=45):
    """Genera una grilla con el valor de la funcion de decision, para
    dibujar un mapa de calor/frontera en 2D en el frontend."""
    xs = np.linspace(x_range[0], x_range[1], steps)
    ys = np.linspace(y_range[0], y_range[1], steps)
    grid_points = []
    for yv in ys:
        for xv in xs:
            grid_points.append([xv, yv])
    grid_points = np.array(grid_points)
    dec = model.decision_function(grid_points)
    return {
        "xs": [round(float(v), 3) for v in xs],
        "ys": [round(float(v), 3) for v in ys],
        "values": [round(float(v), 3) for v in dec],
    }

# --- A. Ejemplo sintetico: circulos concentricos (no separables en 2D) ---
Xc, yc = make_circles(n_samples=260, factor=0.42, noise=0.09, random_state=42)

lin2d = SVC(kernel="linear").fit(Xc, yc)
acc_linear_2d = float(lin2d.score(Xc, yc))

rbf2d = SVC(kernel="rbf", gamma=1.6, C=5).fit(Xc, yc)
acc_rbf_2d = float(rbf2d.score(Xc, yc))

grid_rbf = summarize_2d_grid(rbf2d, (Xc[:, 0].min() - 0.4, Xc[:, 0].max() + 0.4),
                              (Xc[:, 1].min() - 0.4, Xc[:, 1].max() + 0.4))

# Mapeo explicito a 3D: phi(x1,x2) = (x1, x2, x1^2 + x2^2)
Zc = Xc[:, 0] ** 2 + Xc[:, 1] ** 2
X3c = np.column_stack([Xc[:, 0], Xc[:, 1], Zc])
lin3d_c = LinearSVC(max_iter=10000).fit(X3c, yc)
acc_linear_3d_c = float(lin3d_c.score(X3c, yc))
w_c, b_c = lin3d_c.coef_[0], float(lin3d_c.intercept_[0])

kernel_trick["circles"] = {
    "description": "Circulos concentricos: la clase interior y la exterior no se pueden separar con una linea recta en 2D.",
    "points": [
        {"x": round(float(x), 3), "y": round(float(y), 3), "z": round(float(z), 3), "label": int(l)}
        for x, y, z, l in zip(Xc[:, 0], Xc[:, 1], Zc, yc)
    ],
    "acc_linear_2d": round(acc_linear_2d, 3),
    "acc_rbf_2d": round(acc_rbf_2d, 3),
    "acc_linear_3d": round(acc_linear_3d_c, 3),
    "plane": {"w": [round(float(v), 4) for v in w_c], "b": round(b_c, 4)},
    "grid_2d": grid_rbf,
}

# 3D matplotlib figure para reportes (opcional pero util)
fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(Xc[yc == 0, 0], Xc[yc == 0, 1], Zc[yc == 0], c="#E8734A", s=22, label="Clase 0 (interior)")
ax.scatter(Xc[yc == 1, 0], Xc[yc == 1, 1], Zc[yc == 1], c="#17B8C9", s=22, label="Clase 1 (exterior)")
xx, yy = np.meshgrid(np.linspace(Xc[:, 0].min(), Xc[:, 0].max(), 10),
                      np.linspace(Xc[:, 1].min(), Xc[:, 1].max(), 10))
zz = -(w_c[0] * xx + w_c[1] * yy + b_c) / w_c[2]
ax.plot_surface(xx, yy, zz, alpha=0.25, color="gray")
ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("phi(x1,x2) = x1^2 + x2^2")
ax.set_title("Truco del kernel: circulos no separables en 2D\nse vuelven separables por un plano en 3D")
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIG}/svm_kernel_trick_circles.png")
plt.close()

# --- B. Version con datos quimicos reales: MolLogP vs TPSA (Alta vs Baja) ---
chem_sub = df_clean[df_clean["Solubility_Class"] != "Media"].copy()
chem_sub["target_bin"] = (chem_sub["Solubility_Class"] == "Alta").astype(int)
scaler_chem = StandardScaler()
Xchem = scaler_chem.fit_transform(chem_sub[["MolLogP", "TPSA"]])
ychem = chem_sub["target_bin"].values

# muestreo para visualizacion (mantener el pipeline liviano en el frontend)
rng = np.random.default_rng(42)
idx_sample = rng.choice(len(Xchem), size=min(500, len(Xchem)), replace=False)
Xchem_s, ychem_s = Xchem[idx_sample], ychem[idx_sample]

lin_chem = SVC(kernel="linear").fit(Xchem_s, ychem_s)
acc_linear_chem = float(lin_chem.score(Xchem_s, ychem_s))

rbf_chem = SVC(kernel="rbf", gamma="scale", C=5).fit(Xchem_s, ychem_s)
acc_rbf_chem = float(rbf_chem.score(Xchem_s, ychem_s))

grid_rbf_chem = summarize_2d_grid(rbf_chem, (Xchem_s[:, 0].min() - 0.4, Xchem_s[:, 0].max() + 0.4),
                                   (Xchem_s[:, 1].min() - 0.4, Xchem_s[:, 1].max() + 0.4))

# mapeo ilustrativo a 3D inspirado en la forma del kernel RBF: agrega una
# dimension de "distancia al centro" -- no es la proyeccion exacta e infinita
# del kernel RBF real, pero ilustra el mismo principio con datos reales.
Zchem = Xchem_s[:, 0] ** 2 + Xchem_s[:, 1] ** 2
X3chem = np.column_stack([Xchem_s[:, 0], Xchem_s[:, 1], Zchem])
lin3d_chem = LinearSVC(max_iter=10000).fit(X3chem, ychem_s)
acc_linear_3d_chem = float(lin3d_chem.score(X3chem, ychem_s))
w_chem, b_chem = lin3d_chem.coef_[0], float(lin3d_chem.intercept_[0])

kernel_trick["chemistry"] = {
    "description": "MolLogP vs TPSA (estandarizados) para clasificar Solubilidad Alta vs Baja: la frontera real es curva, no una linea recta.",
    "points": [
        {"x": round(float(x), 3), "y": round(float(y), 3), "z": round(float(z), 3), "label": int(l)}
        for x, y, z, l in zip(Xchem_s[:, 0], Xchem_s[:, 1], Zchem, ychem_s)
    ],
    "acc_linear_2d": round(acc_linear_chem, 3),
    "acc_rbf_2d": round(acc_rbf_chem, 3),
    "acc_linear_3d": round(acc_linear_3d_chem, 3),
    "plane": {"w": [round(float(v), 4) for v in w_chem], "b": round(b_chem, 4)},
    "grid_2d": grid_rbf_chem,
}

results["svm_kernel_trick"] = {
    "circles": {k: v for k, v in kernel_trick["circles"].items() if k != "points" and k != "grid_2d"},
    "chemistry": {k: v for k, v in kernel_trick["chemistry"].items() if k != "points" and k != "grid_2d"},
}

with open(f"{RES}/kernel_trick.json", "w") as f:
    json.dump(kernel_trick, f, default=str)

with open(f"{RES}/results_summary.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

df_clean.to_csv(f"{RES}/dataset_processed.csv", index=False)

print("PIPELINE COMPLETADO")
print(json.dumps({k: results[k] for k in [
    "shape", "shape_after_cleaning", "best_k", "best_regression_model", "best_classification_model", "svm_kernel_trick"
]}, indent=2, default=str))

