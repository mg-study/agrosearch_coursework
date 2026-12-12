"""Построение рисунков курсового проекта по файлам results/*.json.

Запуск: python figures.py (после experiment.py; рисунок векторов слов
требует файла w2v.model, который создаётся при первом запуске Word2Vec)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 11, "axes.edgecolor": "#666666",
                     "xtick.color": "#444444", "ytick.color": "#444444", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
FIG = "figures/generated/"; os.makedirs(FIG, exist_ok=True)
from matplotlib.ticker import FuncFormatter
COMMA = FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))
R = json.load(open("results/results.json"))
M = ["TF-IDF", "BM25", "LSA", "Word2Vec", "GloVe", "BM25+QE", "Гибрид"]
C1, C2, GR = "#0f8b8d", "#f28c28", "#9aa5ad"
mean = lambda m, f, k: R["mean"][f"{m}|{f}"][k]

# --- 1. Схема семантического поиска ---------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.4)
def box(x, y, w, h, t, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#333333", lw=1.1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=10.5)
def arr(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.1))
ax.text(0.05, 4.2, "Индексирование (один раз)", fontsize=11, fontweight="bold")
box(0.05, 2.95, 1.6, 0.9, "Коллекция\nпубликаций")
box(2.05, 2.95, 1.7, 0.9, "Предобработка:\nтокены, стоп-слова,\nстемминг")
box(4.15, 2.95, 1.6, 0.9, "Разбиение\nна фрагменты")
box(6.15, 3.45, 3.75, 0.55, "Лексический индекс (TF-IDF, BM25)", "#eaf3f3")
box(6.15, 2.75, 3.75, 0.55, "Векторный индекс (LSA, Word2Vec, GloVe)", "#fce3cc")
arr(1.65, 3.4, 2.05, 3.4); arr(3.75, 3.4, 4.15, 3.4); arr(5.75, 3.55, 6.15, 3.72); arr(5.75, 3.25, 6.15, 3.02)
ax.text(0.05, 2.1, "Поиск (для каждого запроса)", fontsize=11, fontweight="bold")
box(0.05, 0.75, 1.6, 0.9, "Запрос\nпользователя")
box(2.05, 0.75, 1.7, 0.9, "Та же\nпредобработка")
box(4.15, 0.75, 1.6, 0.9, "Вектор\nзапроса")
box(6.15, 0.75, 1.75, 0.9, "Оценка близости\nко всем фрагментам")
box(8.25, 0.75, 1.65, 0.9, "Документы по\nубыванию оценки")
arr(1.65, 1.2, 2.05, 1.2); arr(3.75, 1.2, 4.15, 1.2); arr(5.75, 1.2, 6.15, 1.2); arr(7.9, 1.2, 8.25, 1.2)
arr(8.0, 2.75, 7.1, 1.65)
ax.text(7.75, 2.25, "индексы", fontsize=10, style="italic", color="#555555")
ax.text(8.25, 0.45, "оценка документа = max по его фрагментам", fontsize=9.5, color="#555555")
fig.savefig(FIG + "pipeline.png"); plt.close(fig)

# --- 2. Карта векторов слов Word2Vec (PCA 2D) ------------------------------
from gensim.models import Word2Vec
wv = Word2Vec.load("w2v.model").wv
groups = {"культуры": ["wheat", "barley", "canola", "lupin", "chickpea", "oats", "sorghum", "lentil"],
          "болезни и вредители": ["rust", "blackleg", "nematode", "fusarium", "aphids", "mildew", "septoria"],
          "элементы питания": ["nitrogen", "phosphorus", "potassium", "sulfur", "zinc", "nitrate"],
          "влага": ["drought", "rainfall", "irrigation", "moisture", "evaporation", "waterlogging"]}
words = [w for g in groups.values() for w in g if w in wv.key_to_index]
X = np.vstack([wv[w] for w in words]); X -= X.mean(0)
U, S_, Vt = np.linalg.svd(X, full_matrices=False); P = X @ Vt[:2].T
cols = [C1, C2, "#6a4ce2", "#257de0"]
fig, ax = plt.subplots(figsize=(7.4, 5.2))
i = 0; TXT = []
for (g, ws), c in zip(groups.items(), cols):
    ws = [w for w in ws if w in wv.key_to_index]
    pts = P[i:i + len(ws)]; i += len(ws)
    ax.scatter(pts[:, 0], pts[:, 1], s=46, color=c, edgecolor="white", lw=1, label=g, zorder=3)
    for w, (x, y) in zip(ws, pts):
        TXT.append(ax.text(x, y, w, fontsize=10, color="#222222"))
ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("Главная компонента 1"); ax.set_ylabel("Главная компонента 2")
ax.legend(frameon=False, loc="best", fontsize=10)
from adjustText import adjust_text
adjust_text(TXT, ax=ax, expand=(1.15, 1.3), arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
fig.savefig(FIG + "w2v_map.png"); plt.close(fig)

# --- 3. Основное сравнение (NLQ): MAP и nDCG@10 ----------------------------
fig, ax = plt.subplots(figsize=(8.6, 4))
x = np.arange(len(M))
for j, (k, c) in enumerate([("MAP", C1), ("nDCG@10", C2)]):
    v = [mean(m, "nlq", k) for m in M]
    b = ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=c, label=k)
    for xi, vi in zip(x + (j - 0.5) * 0.38, v):
        ax.text(xi, vi + 0.007, f"{vi:.3f}".replace(".", ","), ha="center", fontsize=8.5)
ax.set_xticks(x, M); ax.set_ylim(0, 0.56); ax.set_ylabel("Значение метрики"); ax.yaxis.set_major_formatter(COMMA)
ax.legend(frameon=False, ncol=2, loc="upper left"); ax.grid(axis="y", alpha=0.3)
fig.savefig(FIG + "main_nlq.png"); plt.close(fig)

# --- 4. KQ против NLQ (MAP) -------------------------------------------------
fig, ax = plt.subplots(figsize=(8.6, 3.6))
for j, (f, c, lab) in enumerate([("kq", GR, "ключевые слова (KQ)"), ("nlq", C1, "вопросы (NLQ)")]):
    v = [mean(m, f, "MAP") for m in M]
    ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=c, label=lab)
ax.set_xticks(x, M); ax.set_ylim(0, 0.5); ax.set_ylabel("MAP"); ax.yaxis.set_major_formatter(COMMA)
ax.legend(frameon=False, ncol=2, loc="upper left"); ax.grid(axis="y", alpha=0.3)
fig.savefig(FIG + "kq_nlq.png"); plt.close(fig)

# --- 5. Вес гибрида и число измерений LSA -----------------------------------
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
a = sorted((float(k), v) for k, v in R["alpha_grid"].items())
axs[0].plot([p[0] for p in a], [p[1] for p in a], "-o", color=C1, lw=2, ms=6, mec="white")
axs[0].axvline(R["alpha"], color=GR, ls="--", lw=1)
axs[0].set_xlabel("Вес BM25 α (0 - только Word2Vec, 1 - только BM25)"); axs[0].set_ylabel("MAP (обучающие темы)")
axs[0].xaxis.set_major_formatter(COMMA); axs[0].yaxis.set_major_formatter(COMMA); axs[1].yaxis.set_major_formatter(COMMA)
axs[0].grid(alpha=0.3); axs[0].set_title("а) Вес BM25 в гибридном методе", fontsize=11)
lk = sorted((int(k), v["MAP"]) for k, v in R["lsa_k"].items())
axs[1].plot([p[0] for p in lk], [p[1] for p in lk], "-o", color=C2, lw=2, ms=6, mec="white")
axs[1].set_xlabel("Число измерений LSA k"); axs[1].set_ylabel("MAP (все темы)"); axs[1].grid(alpha=0.3)
axs[1].set_title("б) Число измерений LSA", fontsize=11)
fig.tight_layout(); fig.savefig(FIG + "params.png"); plt.close(fig)

# --- 6. Тепловая карта параметров BM25 --------------------------------------
k1s, bs = [0.6, 0.9, 1.2, 1.5, 2.0], [0.3, 0.5, 0.75, 0.9]
G = np.array([[R["bm25_grid"][f"{k}|{b}"] for b in bs] for k in k1s])
fig, ax = plt.subplots(figsize=(6, 3.8))
im = ax.imshow(G, cmap="Blues", aspect="auto", vmin=G.min() - 0.01, vmax=G.max())
ax.set_xticks(range(len(bs)), [str(b).replace(".", ",") for b in bs]); ax.set_yticks(range(len(k1s)), [str(k).replace(".", ",") for k in k1s])
ax.set_xlabel("b"); ax.set_ylabel("k1"); ax.spines[:].set_visible(False)
for i in range(len(k1s)):
    for j in range(len(bs)):
        ax.text(j, i, f"{G[i, j]:.3f}".replace(".", ","), ha="center", va="center", fontsize=10,
                color="white" if G[i, j] > G.min() + 0.6 * (G.max() - G.min()) else "#191919",
                fontweight="bold" if G[i, j] == G.max() else "normal")
cb = fig.colorbar(im, ax=ax, label="MAP (обучающие темы)"); cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.3f}".replace(".", ",")))
fig.savefig(FIG + "bm25_grid.png"); plt.close(fig)

# --- 7. По темам: AP гибрида против BM25 ------------------------------------
a = np.array([r["MAP"] for r in R["runs"]["BM25|nlq"]]); h = np.array([r["MAP"] for r in R["runs"]["Гибрид|nlq"]])
fig, ax = plt.subplots(figsize=(5.4, 5.2))
better = h > a + 1e-9; worse = h < a - 1e-9; same = ~(better | worse)
ax.scatter(a[better], h[better], s=22, color=C1, label=f"гибрид лучше ({better.sum()})", zorder=3)
ax.scatter(a[worse], h[worse], s=22, color=C2, label=f"BM25 лучше ({worse.sum()})", zorder=3)
ax.scatter(a[same], h[same], s=22, color=GR, label=f"одинаково ({same.sum()})", zorder=3)
ax.plot([0, 1], [0, 1], color="#666666", lw=1, ls="--")
ax.set_xlabel("Средняя точность BM25 по теме"); ax.set_ylabel("Средняя точность гибрида по теме")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.xaxis.set_major_formatter(COMMA); ax.yaxis.set_major_formatter(COMMA); ax.grid(alpha=0.3); ax.legend(frameon=False, loc="lower right", fontsize=9.5)
fig.savefig(FIG + "per_topic.png"); plt.close(fig)

# --- 8. Нейросетевые модели (результаты из notebooks/SBERT_E5_Colab.ipynb) ---
N = json.load(open("results/neural_results.json"))
def get(m, k):
    if m in ("Word2Vec", "Гибрид\n(BM25+W2V)"):
        key = "Word2Vec" if m == "Word2Vec" else "Гибрид"
        return R["mean"][f"{key}|nlq"][k]
    return N["all"][f"{m.replace(chr(10), '')}|nlq"][k]
M = ["BM25", "Word2Vec", "Sentence-BERT", "E5", "Гибрид\n(BM25+W2V)", "BM25+\nSentence-BERT", "BM25+E5"]
x = np.arange(len(M)); fig, ax = plt.subplots(figsize=(9.2, 4))
for j, (k, c) in enumerate([("MAP", "#0f8b8d"), ("nDCG@10", "#f28c28")]):
    v = [get(m, k) for m in M]
    ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=c, label=k)
    for xi, vi in zip(x + (j - 0.5) * 0.38, v):
        ax.text(xi, vi + 0.007, f"{vi:.3f}".replace(".", ","), ha="center", fontsize=8.5)
ax.set_xticks(x, M, fontsize=10); ax.set_ylim(0, 0.6); ax.set_ylabel("Значение метрики")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}".replace(".", ",")))
ax.legend(frameon=False, ncol=2, loc="upper left"); ax.grid(axis="y", alpha=0.3)
fig.savefig(FIG + "neural.png")
print("ok")
