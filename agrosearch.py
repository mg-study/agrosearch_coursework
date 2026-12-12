# -*- coding: utf-8 -*-
"""
AgroSearch - приложение для разработки и сравнительного анализа методов
семантического поиска в научных публикациях по агрономии.

Возможности:
  * загрузка коллекции документов (отчёты GRDC в формате JSON или файлы TXT);
  * разбиение документов на фрагменты и построение поисковых индексов;
  * поиск семью методами: TF-IDF, BM25, LSA, Word2Vec, GloVe,
    BM25 с семантическим расширением запроса, гибридный поиск;
  * оценка качества на тестовой коллекции Ag-valuate (MAP, nDCG@10, P@10,
    Recall@100, MRR) и сравнение всех методов;
  * пошаговый расчёт контрольного примера TF-IDF.

Зависимости: numpy, scipy, scikit-learn, nltk, gensim, matplotlib;
необязательно: spacy + en_core_web_lg (для метода GloVe).
Запуск: python agrosearch.py
"""

import csv
import glob
import json
import math
import os
import re
import time
import collections
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.decomposition import TruncatedSVD
from nltk.stem import PorterStemmer
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

METHODS = ["TF-IDF", "BM25", "LSA", "Word2Vec", "GloVe", "BM25+QE", "Гибрид"]
METRICS = ["MAP", "nDCG@10", "P@10", "Recall@100", "MRR"]
HERE = os.path.dirname(os.path.abspath(__file__))
STOP = set(ENGLISH_STOP_WORDS)
TOKEN = re.compile(r"[a-z][a-z0-9\-]+")
STEMMER = PorterStemmer()
STEM_CACHE = {}


# ----------------------------------------------------------------------------
# Загрузка и подготовка данных
# ----------------------------------------------------------------------------
def load_collection(path):
    """Читает документы: JSON-отчёты GRDC или текстовые файлы TXT из папки."""
    docs = []
    for f in sorted(glob.glob(os.path.join(path, "*.json"))):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        docs.append(
            {
                "id": os.path.basename(f)[:-5],
                "title": d.get("report_title") or "",
                "text": d.get("text") or "",
                "year": (d.get("complete_date") or "")[:4],
            }
        )
    for f in sorted(glob.glob(os.path.join(path, "*.txt"))):
        with open(f, encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
        docs.append(
            {
                "id": os.path.basename(f)[:-4],
                "title": text.strip().split("\n")[0][:120],
                "text": text,
                "year": "",
            }
        )
    if not docs:
        raise ValueError("В папке нет файлов JSON или TXT")
    return docs


def load_topics(path, ids):
    """Темы Ag-valuate: запросы, вопросы и оценки релевантности документов."""
    q = os.path.join(path, "queries")
    kq = {
        r[0]: r[1].strip()
        for r in csv.reader(open(os.path.join(q, "agask_queries-all.csv")))
    }
    nlq, test = {}, set()
    for fn in ["agask_questions-test50.csv", "agask_questions-train_not50.csv"]:
        for r in csv.reader(open(os.path.join(q, fn))):
            nlq[r[0]] = r[1].strip()
            if "test50" in fn:
                test.add(r[0])
    known = set(ids)
    qrels = collections.defaultdict(dict)
    for fn in ["qrel-assigned_questions.tsv", "qrel-known_item-passage.tsv"]:
        for line in open(os.path.join(path, "qrels", fn)):
            qid, _, pid, rel = line.split()
            doc = pid.rsplit("-", 1)[0]
            if doc in known:
                qrels[qid][doc] = max(qrels[qid].get(doc, 0), int(rel))
    topics = []
    for qid, rels in qrels.items():
        if any(v > 0 for v in rels.values()) and qid in kq and qid in nlq:
            topics.append(
                {
                    "id": qid,
                    "kq": kq[qid],
                    "nlq": nlq[qid],
                    "qrels": rels,
                    "test": qid in test,
                }
            )
    return topics


def tokenize(text, stem=True):
    """Нижний регистр, слова из букв и цифр, без стоп-слов; стемминг Портера."""
    toks = [t.strip("-") for t in TOKEN.findall(text.lower())]
    toks = [t for t in toks if len(t) > 1 and t not in STOP]
    if not stem:
        return toks
    out = []
    for t in toks:
        s = STEM_CACHE.get(t)
        if s is None:
            s = STEM_CACHE[t] = STEMMER.stem(t)
        out.append(s)
    return out


def chunk_documents(docs, size=200):
    """Делит документы на фрагменты по size слов и добавляет к ним заголовок."""
    chunks, owner = [], []
    for i, d in enumerate(docs):
        words = d["text"].split()
        for start in range(0, max(len(words), 1), size):
            chunks.append(
                d["title"] + ". " + " ".join(words[start : start + size])
            )
            owner.append(i)
    return chunks, np.array(owner)


def aggregate_maxp(chunk_scores, owner, n_docs):
    """Оценка документа равна максимальной оценке среди его фрагментов."""
    out = np.full(n_docs, -np.inf)
    np.maximum.at(out, owner, chunk_scores)
    return out


# ----------------------------------------------------------------------------
# Лексические методы: TF-IDF и BM25 (собственная реализация)
# ----------------------------------------------------------------------------
def count_matrix(chunk_tokens):
    """Матрица частот терминов «фрагмент x термин» и словарь."""
    vec = CountVectorizer(analyzer=lambda x: x, min_df=2)
    tf = vec.fit_transform(chunk_tokens).astype(np.float32)
    return tf.tocsr(), vec.vocabulary_


def build_tfidf_index(chunk_tokens):
    """TF-IDF (схема ltc): вес (1 + lg tf) * lg(N / df), векторы длины 1."""
    tf, vocab = count_matrix(chunk_tokens)
    n = tf.shape[0]
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.log10(n / df).astype(np.float32)
    w = tf.copy()
    w.data = (1 + np.log10(w.data)) * idf[w.indices]
    norms = np.sqrt(np.asarray(w.multiply(w).sum(axis=1)).ravel()) + 1e-9
    w = sparse.diags(1 / norms) @ w
    return {"W": w.tocsr(), "vocab": vocab, "idf": idf}


def tfidf_score(index, q_tokens):
    """Косинусная мера между вектором запроса и векторами фрагментов."""
    counts = collections.Counter(t for t in q_tokens if t in index["vocab"])
    if not counts:
        return np.zeros(index["W"].shape[0])
    cols = [index["vocab"][t] for t in counts]
    q = np.array(
        [
            (1 + math.log10(c)) * index["idf"][j]
            for c, j in zip(counts.values(), cols)
        ]
    )
    q /= np.linalg.norm(q) + 1e-9
    return np.asarray(index["W"][:, cols] @ q).ravel()


def build_bm25_index(chunk_tokens, k1=1.2, b=0.75):
    """BM25: заранее вычисляет вклад каждого термина в оценку фрагмента."""
    tf, vocab = count_matrix(chunk_tokens)
    n = tf.shape[0]
    dl = np.asarray(tf.sum(axis=1)).ravel()
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
    t = tf.tocoo()
    denom = t.data + k1 * (1 - b + b * dl[t.row] / dl.mean())
    w = t.data * (k1 + 1) / denom * idf[t.col]
    W = sparse.csr_matrix((w, (t.row, t.col)), shape=tf.shape).tocsc()
    return {"W": W, "vocab": vocab, "idf": idf, "k1": k1, "b": b}


def bm25_score(index, q_tokens, weights=None):
    """Сумма вкладов терминов запроса (weights - веса, по умолчанию 1)."""
    cols, ws = [], []
    for i, t in enumerate(q_tokens):
        if t in index["vocab"]:
            cols.append(index["vocab"][t])
            ws.append(1.0 if weights is None else weights[i])
    if not cols:
        return np.zeros(index["W"].shape[0])
    return np.asarray(index["W"][:, cols] @ np.array(ws, np.float32)).ravel()


# ----------------------------------------------------------------------------
# Семантические методы: LSA, Word2Vec, GloVe
# ----------------------------------------------------------------------------
def build_lsa_index(tfidf_index, k=300):
    """LSA: сингулярное разложение матрицы TF-IDF до k скрытых измерений."""
    svd = TruncatedSVD(k, random_state=42, algorithm="randomized", n_iter=5)
    z = svd.fit_transform(tfidf_index["W"])
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
    return {"Z": z.astype(np.float32), "svd": svd, "tfidf": tfidf_index}


def lsa_score(index, q_tokens):
    """Проекция запроса в пространство LSA и косинусная мера."""
    tf = index["tfidf"]
    counts = collections.Counter(t for t in q_tokens if t in tf["vocab"])
    q = sparse.lil_matrix((1, tf["W"].shape[1]), dtype=np.float32)
    for t, c in counts.items():
        q[0, tf["vocab"][t]] = (1 + math.log10(c)) * tf["idf"][tf["vocab"][t]]
    v = index["svd"].transform(q.tocsr())[0]
    return index["Z"] @ (v / (np.linalg.norm(v) + 1e-9))


def train_word2vec(raw_tokens, path):
    """Обучает Word2Vec (skip-gram, 300 измерений) или загружает модель."""
    from gensim.models import Word2Vec

    if os.path.exists(path):
        return Word2Vec.load(path).wv
    model = Word2Vec(
        sentences=raw_tokens,
        vector_size=300,
        window=5,
        min_count=5,
        sg=1,
        negative=5,
        epochs=5,
        workers=2,
        seed=42,
    )
    model.save(path)
    return model.wv


def load_glove(freq):
    """Векторы GloVe из модели spaCy en_core_web_lg для слов коллекции."""
    import spacy

    nlp = spacy.load("en_core_web_lg")
    table = {}
    for w in freq:
        key = nlp.vocab.strings.add(w)
        if key in nlp.vocab.vectors:
            table[w] = nlp.vocab.vectors[key]
    return table


def sif_vector(tokens, vectors, freq, total, a=1e-3, dim=300):
    """Взвешенное среднее векторов слов с весами a / (a + p(w))."""
    v, s = np.zeros(dim, np.float32), 0.0
    for t in tokens:
        if t in vectors:
            w = a / (a + freq.get(t, 0) / total)
            v += w * vectors[t]
            s += w
    return v / s if s else v


def build_embedding_index(raw_tokens, vectors, freq, total):
    """Векторы всех фрагментов; из них вычитается общий средний компонент."""
    e = np.vstack([sif_vector(t, vectors, freq, total) for t in raw_tokens])
    mu = e.mean(axis=0)
    e -= mu
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
    return {
        "E": e.astype(np.float32),
        "mu": mu,
        "vectors": vectors,
        "freq": freq,
        "total": total,
    }


def embedding_score(index, raw_q):
    """Косинусная мера между вектором запроса и векторами фрагментов."""
    q = (
        sif_vector(raw_q, index["vectors"], index["freq"], index["total"])
        - index["mu"]
    )
    return index["E"] @ (q / (np.linalg.norm(q) + 1e-9))


def expand_query(raw_q, wv, topn=3, threshold=0.6):
    """Семантическое расширение запроса близкими по смыслу словами Word2Vec."""
    extra = []
    for t in raw_q:
        if t in wv.key_to_index:
            extra += [
                w for w, s in wv.most_similar(t, topn=topn) if s >= threshold
            ]
    return extra


def minmax(x):
    """Приведение оценок к диапазону [0; 1]."""
    lo, hi = np.min(x), np.max(x)
    return (x - lo) / (hi - lo + 1e-12)


# ----------------------------------------------------------------------------
# Поисковая система: индексы и единая функция поиска
# ----------------------------------------------------------------------------
class Engine:
    """Хранит коллекцию, фрагменты и построенные индексы."""

    def __init__(self, docs, chunk_size=200):
        self.docs = docs
        self.chunks, self.owner = chunk_documents(docs, chunk_size)
        self.tok = [tokenize(c, True) for c in self.chunks]
        self.raw = [tokenize(c, False) for c in self.chunks]
        self.freq = collections.Counter(t for x in self.raw for t in x)
        self.total = sum(self.freq.values())
        self.idx, self.build_time = {}, {}
        self.wv = None

    def ensure(self, method, params):
        """Строит индекс, нужный методу, если он ещё не построен."""
        need = {
            "TF-IDF": ["tfidf"],
            "BM25": ["bm25"],
            "LSA": ["tfidf", "lsa"],
            "Word2Vec": ["w2v"],
            "GloVe": ["glove"],
            "BM25+QE": ["bm25", "w2v"],
            "Гибрид": ["bm25", "w2v"],
        }[method]
        for name in need:
            key = name if name != "bm25" else f"bm25_{params['k1']}_{params['b']}"
            if name == "lsa":
                key = f"lsa_{params['lsa_k']}"
            if key in self.idx:
                continue
            t0 = time.perf_counter()
            if name == "tfidf":
                self.idx[key] = build_tfidf_index(self.tok)
            elif name == "bm25":
                self.idx[key] = build_bm25_index(
                    self.tok, params["k1"], params["b"]
                )
            elif name == "lsa":
                self.idx[key] = build_lsa_index(
                    self.idx["tfidf"], params["lsa_k"]
                )
            elif name == "w2v":
                self.wv = train_word2vec(
                    self.raw, os.path.join(HERE, "w2v.model")
                )
                vec = {w: self.wv[w] for w in self.wv.key_to_index}
                self.idx[key] = build_embedding_index(
                    self.raw, vec, self.freq, self.total
                )
            elif name == "glove":
                self.idx[key] = build_embedding_index(
                    self.raw, load_glove(self.freq), self.freq, self.total
                )
            self.build_time[key] = time.perf_counter() - t0

    def doc_scores(self, method, query, params):
        """Оценки всех документов для запроса выбранным методом."""
        self.ensure(method, params)
        bm = self.idx.get(f"bm25_{params['k1']}_{params['b']}")
        stem_q, raw_q = tokenize(query, True), tokenize(query, False)
        if method == "TF-IDF":
            s = tfidf_score(self.idx["tfidf"], stem_q)
        elif method == "BM25":
            s = bm25_score(bm, stem_q)
        elif method == "LSA":
            s = lsa_score(self.idx[f"lsa_{params['lsa_k']}"], stem_q)
        elif method == "Word2Vec":
            s = embedding_score(self.idx["w2v"], raw_q)
        elif method == "GloVe":
            s = embedding_score(self.idx["glove"], raw_q)
        elif method == "BM25+QE":
            extra = [STEMMER.stem(w) for w in expand_query(raw_q, self.wv)]
            s = bm25_score(
                bm, stem_q + extra, [1.0] * len(stem_q) + [0.3] * len(extra)
            )
        else:  # гибрид: взвешенная сумма нормированных оценок BM25 и Word2Vec
            a = params["alpha"]
            b25 = aggregate_maxp(
                bm25_score(bm, stem_q), self.owner, len(self.docs)
            )
            emb = aggregate_maxp(
                embedding_score(self.idx["w2v"], raw_q),
                self.owner,
                len(self.docs),
            )
            return a * minmax(b25) + (1 - a) * minmax(emb)
        return aggregate_maxp(s, self.owner, len(self.docs))

    def search(self, method, query, params, top_n=20):
        """Возвращает top_n пар (номер документа, оценка) по убыванию оценки."""
        s = self.doc_scores(method, query, params)
        order = np.argsort(-s)[:top_n]
        return [(int(i), float(s[i])) for i in order]


# ----------------------------------------------------------------------------
# Оценка качества поиска
# ----------------------------------------------------------------------------
def evaluate_ranking(ranking, qrels, k=10):
    """Метрики запроса; ranking - id документов, qrels - {id: 0, 1 или 2}."""
    rel = {d for d, r in qrels.items() if r > 0}
    hits, ap, rr = 0, 0.0, 0.0
    for i, d in enumerate(ranking[:1000], 1):
        if d in rel:
            hits += 1
            ap += hits / i
            if rr == 0:
                rr = 1 / i
    dcg = sum(
        (2 ** qrels.get(d, 0) - 1) / math.log2(i + 2)
        for i, d in enumerate(ranking[:k])
    )
    ideal = sorted((2**r - 1 for r in qrels.values() if r > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return {
        "MAP": ap / len(rel),
        "nDCG@10": dcg / idcg if idcg else 0.0,
        "P@10": sum(d in rel for d in ranking[:k]) / k,
        "Recall@100": sum(d in rel for d in ranking[:100]) / len(rel),
        "MRR": rr,
    }


def evaluate_method(engine, topics, method, field, params):
    """Средние метрики метода по всем темам и среднее время одного запроса."""
    ids = [d["id"] for d in engine.docs]
    rows, times = [], []
    for t in topics:
        t0 = time.perf_counter()
        s = engine.doc_scores(method, t[field], params)
        ranking = [ids[i] for i in np.argsort(-s)[:1000]]
        times.append(time.perf_counter() - t0)
        rows.append(evaluate_ranking(ranking, t["qrels"]))
    res = {m: float(np.mean([r[m] for r in rows])) for m in METRICS}
    res["time_ms"] = 1000 * float(np.mean(times))
    return res, rows


def best_snippet(engine, doc_idx, query, width=60):
    """Фрагмент документа с наибольшим числом слов запроса."""
    q = set(tokenize(query, True))
    best, best_hits = "", -1
    for ci in np.where(engine.owner == doc_idx)[0]:
        hits = sum(t in q for t in engine.tok[ci])
        if hits > best_hits:
            best, best_hits = engine.chunks[ci], hits
    words = best.split()
    return " ".join(words[:width]) + (" ..." if len(words) > width else "")


# ----------------------------------------------------------------------------
# Контрольный пример: TF-IDF вручную (Manning et al., Example 6.4)
# ----------------------------------------------------------------------------
EXAMPLE = {
    "N": 1_000_000,
    "rows": [
        ("auto", 5000, 0, 1),
        ("best", 50000, 1, 0),
        ("car", 10000, 1, 1),
        ("insurance", 1000, 1, 2),
    ],
}


def tfidf_example(rows, n):
    """Шаги расчёта: idf, веса запроса, нормированные tf документа, итог."""
    idf = [math.log10(n / df) for _, df, _, _ in rows]
    wq = [tq * i for (_, _, tq, _), i in zip(rows, idf)]
    norm = math.sqrt(sum(td**2 for *_, td in rows))
    wd = [td / norm for *_, td in rows]
    prod = [a * b for a, b in zip(wq, wd)]
    return {"idf": idf, "wq": wq, "wd": wd, "prod": prod, "score": sum(prod)}


# ----------------------------------------------------------------------------
# Графический интерфейс
# ----------------------------------------------------------------------------
class App(tk.Tk):
    """Главное окно приложения."""

    def __init__(self):
        super().__init__()
        self.title("AgroSearch - семантический поиск в публикациях по агрономии")
        self.geometry("1240x870")
        self.minsize(1050, 680)
        self.engine, self.topics, self.results, self.last_eval = None, [], [], {}
        self.build_ui()

    # ---------- построение интерфейса ----------
    def build_ui(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TLabelframe.Label", font=("DejaVu Sans", 10, "bold"))
        style.configure("Accent.TButton", font=("DejaVu Sans", 10, "bold"))
        self.status = tk.StringVar(value="Загрузите коллекцию документов")
        ttk.Label(
            self,
            textvariable=self.status,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=(8, 2),
        ).pack(side=tk.BOTTOM, fill=tk.X)

        left = ttk.Frame(self, padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y)
        box = ttk.LabelFrame(left, text="1. Коллекция", padding=8)
        box.pack(fill=tk.X)
        self.path_var = tk.StringVar(value=os.path.join(HERE, "data", "grdc"))
        ttk.Entry(box, textvariable=self.path_var, width=34).pack(fill=tk.X)
        row = ttk.Frame(box)
        row.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(row, text="Обзор…", command=self.on_browse).pack(side=tk.LEFT)
        ttk.Button(row, text="Загрузить", command=self.on_load).pack(
            side=tk.LEFT, padx=6
        )
        self.info_var = tk.StringVar(value="Коллекция не загружена")
        ttk.Label(
            box, textvariable=self.info_var, foreground="#555555", justify=tk.LEFT
        ).pack(anchor=tk.W, pady=(6, 0))

        box = ttk.LabelFrame(left, text="2. Метод поиска", padding=8)
        box.pack(fill=tk.X, pady=8)
        self.method_var = tk.StringVar(value="BM25")
        for m in METHODS:
            ttk.Radiobutton(
                box,
                text=m,
                value=m,
                variable=self.method_var,
                command=self.on_method_change,
            ).pack(anchor=tk.W)

        box = ttk.LabelFrame(left, text="3. Параметры", padding=8)
        box.pack(fill=tk.X)
        self.params = {
            "k1": tk.StringVar(value="1.2"),
            "b": tk.StringVar(value="0.75"),
            "lsa_k": tk.StringVar(value="300"),
            "alpha": tk.StringVar(value="0.6"),
            "top_n": tk.StringVar(value="20"),
        }
        labels = {
            "k1": "k1 (BM25)",
            "b": "b (BM25)",
            "lsa_k": "Измерений LSA",
            "alpha": "Вес BM25 в гибриде",
            "top_n": "Результатов",
        }
        self.param_widgets = {}
        for i, (key, var) in enumerate(self.params.items()):
            lab = ttk.Label(box, text=labels[key])
            ent = ttk.Entry(box, textvariable=var, width=7)
            lab.grid(row=i, column=0, sticky=tk.W, pady=2)
            ent.grid(row=i, column=1, sticky=tk.E, padx=(8, 0), pady=2)
            self.param_widgets[key] = ent

        box = ttk.LabelFrame(left, text="4. Оценка качества", padding=8)
        box.pack(fill=tk.X, pady=8)
        self.field_var = tk.StringVar(value="nlq")
        ttk.Radiobutton(
            box, text="Вопросы (NLQ)", value="nlq", variable=self.field_var
        ).pack(anchor=tk.W)
        ttk.Radiobutton(
            box, text="Ключевые слова (KQ)", value="kq", variable=self.field_var
        ).pack(anchor=tk.W)
        ttk.Button(box, text="Оценить метод", command=self.on_evaluate).pack(
            fill=tk.X, pady=(6, 2)
        )
        ttk.Button(box, text="Сравнить все методы", command=self.on_compare).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(
            left, text="Экспорт результатов (CSV)…", command=self.on_export
        ).pack(fill=tk.X)

        right = ttk.Frame(self, padding=(0, 10, 10, 10))
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill=tk.BOTH, expand=True)

        tab = ttk.Frame(self.tabs, padding=8)
        top = ttk.Frame(tab)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Запрос:").pack(side=tk.LEFT)
        self.query_var = tk.StringVar()
        q = ttk.Entry(top, textvariable=self.query_var, font=("DejaVu Sans", 11))
        q.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        q.bind("<Return>", lambda e: self.on_search())
        ttk.Button(
            top, text="Найти", style="Accent.TButton", command=self.on_search
        ).pack(side=tk.LEFT)
        cols = ("rank", "score", "title", "year", "id")
        self.tree = ttk.Treeview(tab, columns=cols, show="headings", height=11)
        for c, t, w in zip(
            cols,
            ["№", "Оценка", "Название документа", "Год", "Документ"],
            [40, 80, 610, 60, 110],
        ):
            self.tree.heading(c, text=t)
            self.tree.column(
                c, width=w, anchor=tk.W if c == "title" else tk.CENTER
            )
        self.tree.pack(fill=tk.BOTH, expand=True, pady=8)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.on_result_select())
        ttk.Label(tab, text="Наиболее подходящий фрагмент документа:").pack(
            anchor=tk.W
        )
        self.snippet = tk.Text(
            tab, height=8, wrap=tk.WORD, font=("DejaVu Sans", 10)
        )
        self.snippet.tag_configure("hit", background="#ffe08a")
        self.snippet.pack(fill=tk.BOTH)
        self.tabs.add(tab, text="Поиск")

        tab = ttk.Frame(self.tabs, padding=8)
        cols = ["method"] + METRICS + ["time"]
        self.eval_tree = ttk.Treeview(
            tab, columns=cols, show="headings", height=8
        )
        for c, t in zip(cols, ["Метод"] + METRICS + ["Время, мс"]):
            self.eval_tree.heading(c, text=t)
            self.eval_tree.column(c, width=110, anchor=tk.CENTER)
        self.eval_tree.pack(fill=tk.X)
        self.fig = Figure(figsize=(8, 3.8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=tab)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.tabs.add(tab, text="Оценка качества")

        tab = ttk.Frame(self.tabs, padding=8)
        ttk.Label(
            tab,
            text="Пример 6.4 из книги Manning C.D. et al. «Introduction to "
            "Information Retrieval»: запрос «best car insurance», N = 1 000 000",
        ).pack(anchor=tk.W)
        cols = ("term", "df", "tq", "td")
        self.ex_tree = ttk.Treeview(tab, columns=cols, show="headings", height=4)
        for c, t in zip(cols, ["Термин", "df", "tf в запросе", "tf в документе"]):
            self.ex_tree.heading(c, text=t)
            self.ex_tree.column(c, width=150, anchor=tk.CENTER)
        for r in EXAMPLE["rows"]:
            self.ex_tree.insert("", tk.END, values=r)
        self.ex_tree.pack(fill=tk.X, pady=6)
        ttk.Button(tab, text="Рассчитать", command=self.on_control_example).pack(
            anchor=tk.W
        )
        self.ex_text = tk.Text(tab, height=16, font=("DejaVu Sans Mono", 10))
        self.ex_text.pack(fill=tk.BOTH, expand=True, pady=6)
        self.tabs.add(tab, text="Контрольный пример")
        self.on_method_change()

    # ---------- обработчики событий ----------
    def on_browse(self):
        """Выбор папки с коллекцией документов."""
        path = filedialog.askdirectory(initialdir=self.path_var.get())
        if path:
            self.path_var.set(path)

    def on_load(self):
        """Загружает коллекцию, делит её на фрагменты и ищет темы Ag-valuate."""
        try:
            self.status.set("Загрузка и предобработка коллекции…")
            self.update_idletasks()
            t0 = time.perf_counter()
            docs = load_collection(self.path_var.get())
            self.engine = Engine(docs)
            qpath = os.path.join(
                os.path.dirname(self.path_var.get()), "agvaluate", "data"
            )
            self.topics = (
                load_topics(qpath, [d["id"] for d in docs])
                if os.path.isdir(qpath)
                else []
            )
        except Exception as err:
            messagebox.showerror("Ошибка загрузки", str(err))
            self.status.set("Ошибка загрузки")
            return
        e = self.engine
        self.info_var.set(
            f"Документов: {len(e.docs)}\nФрагментов: {len(e.chunks)}\n"
            f"Слов в словаре: {len(e.freq)}\nТем для оценки: {len(self.topics)}"
        )
        self.status.set(
            f"Коллекция загружена за {time.perf_counter() - t0:.1f} с"
        )

    def on_method_change(self):
        """Делает доступными только параметры выбранного метода."""
        used = {
            "TF-IDF": [],
            "BM25": ["k1", "b"],
            "LSA": ["lsa_k"],
            "Word2Vec": [],
            "GloVe": [],
            "BM25+QE": ["k1", "b"],
            "Гибрид": ["k1", "b", "alpha"],
        }
        for key, ent in self.param_widgets.items():
            ok = key == "top_n" or key in used[self.method_var.get()]
            ent.configure(state=tk.NORMAL if ok else tk.DISABLED)

    def read_params(self):
        """Проверяет и возвращает параметры методов."""
        try:
            p = {
                "k1": float(self.params["k1"].get()),
                "b": float(self.params["b"].get()),
                "lsa_k": int(self.params["lsa_k"].get()),
                "alpha": float(self.params["alpha"].get()),
                "top_n": int(self.params["top_n"].get()),
            }
        except ValueError:
            raise ValueError("Параметры должны быть числами")
        if p["k1"] <= 0 or not 0 <= p["b"] <= 1 or not 0 <= p["alpha"] <= 1:
            raise ValueError("Допустимо: k1 > 0, 0 ≤ b ≤ 1, 0 ≤ вес ≤ 1")
        if not 2 <= p["lsa_k"] <= 1000 or not 1 <= p["top_n"] <= 500:
            raise ValueError(
                "Допустимо: 2 ≤ измерений LSA ≤ 1000, 1 ≤ результатов ≤ 500"
            )
        return p

    def check_ready(self):
        if self.engine is None:
            raise ValueError("Сначала загрузите коллекцию документов")

    def on_search(self):
        """Выполняет поиск выбранным методом и выводит список документов."""
        try:
            self.check_ready()
            query = self.query_var.get().strip()
            if not query:
                raise ValueError("Введите запрос")
            p = self.read_params()
            method = self.method_var.get()
            self.status.set(f"Поиск методом {method}…")
            self.update_idletasks()
            t0 = time.perf_counter()
            self.results = self.engine.search(method, query, p, p["top_n"])
            sec = time.perf_counter() - t0
        except Exception as err:
            messagebox.showerror("Ошибка", str(err))
            return
        self.tree.delete(*self.tree.get_children())
        for r, (i, s) in enumerate(self.results, 1):
            d = self.engine.docs[i]
            self.tree.insert(
                "",
                tk.END,
                iid=str(i),
                values=(r, f"{s:.4f}", d["title"], d["year"], d["id"]),
            )
        self.snippet.delete("1.0", tk.END)
        self.status.set(
            f"{method}: найдено за {sec:.2f} с (включая построение индекса)"
        )

    def on_result_select(self):
        """Показывает фрагмент документа с выделенными словами запроса."""
        sel = self.tree.selection()
        if not sel:
            return
        text = best_snippet(self.engine, int(sel[0]), self.query_var.get())
        self.snippet.delete("1.0", tk.END)
        self.snippet.insert("1.0", text)
        q = set(tokenize(self.query_var.get(), True))
        for m in re.finditer(r"[A-Za-z][A-Za-z0-9\-]+", text):
            if tokenize(m.group(), True) and tokenize(m.group(), True)[0] in q:
                self.snippet.tag_add(
                    "hit", f"1.0+{m.start()}c", f"1.0+{m.end()}c"
                )

    def on_evaluate(self):
        """Оценивает выбранный метод на темах Ag-valuate."""
        self.run_evaluation([self.method_var.get()])

    def on_compare(self):
        """Оценивает все методы и строит диаграмму значений MAP и nDCG@10."""
        self.run_evaluation(METHODS)

    def run_evaluation(self, methods):
        try:
            self.check_ready()
            if not self.topics:
                raise ValueError("Темы Ag-valuate не найдены рядом с коллекцией")
            p = self.read_params()
        except Exception as err:
            messagebox.showerror("Ошибка", str(err))
            return
        field = self.field_var.get()
        self.eval_tree.delete(*self.eval_tree.get_children())
        self.last_eval = {}
        for m in methods:
            self.status.set(f"Оценка: {m}…")
            self.update()
            try:
                res, _ = evaluate_method(self.engine, self.topics, m, field, p)
            except Exception as err:
                self.eval_tree.insert(
                    "", tk.END, values=(m, "ошибка", str(err)[:40])
                )
                continue
            self.last_eval[m] = res
            self.eval_tree.insert(
                "",
                tk.END,
                values=[m]
                + [f"{res[k]:.3f}" for k in METRICS]
                + [f"{res['time_ms']:.0f}"],
            )
        self.draw_chart()
        self.tabs.select(1)
        self.status.set(
            f"Оценка завершена: {len(self.topics)} тем, запросы {field.upper()}"
        )

    def draw_chart(self):
        """Столбчатая диаграмма MAP и nDCG@10 по методам."""
        self.ax.clear()
        names = list(self.last_eval)
        x = np.arange(len(names))
        for j, (k, c) in enumerate([("MAP", "#0f8b8d"), ("nDCG@10", "#f28c28")]):
            vals = [self.last_eval[n][k] for n in names]
            self.ax.bar(x + (j - 0.5) * 0.38, vals, 0.36, color=c, label=k)
        self.ax.set_xticks(x, names)
        self.ax.set_ylim(0, 0.6)
        self.ax.legend(frameon=False)
        self.ax.grid(axis="y", alpha=0.3)
        self.fig.tight_layout()
        self.canvas.draw()

    def on_control_example(self):
        """Пошаговый расчёт контрольного примера TF-IDF."""
        rows = [
            tuple(self.ex_tree.item(i)["values"])
            for i in self.ex_tree.get_children()
        ]
        rows = [(t, int(df), int(tq), int(td)) for t, df, tq, td in rows]
        r = tfidf_example(rows, EXAMPLE["N"])
        lines = [
            f"{'Термин':<11}{'idf':>8}{'w запроса':>11}"
            f"{'w документа':>13}{'Произв.':>10}"
        ]
        for (t, *_), idf, wq, wd, pr in zip(
            rows, r["idf"], r["wq"], r["wd"], r["prod"]
        ):
            lines.append(f"{t:<11}{idf:>8.3f}{wq:>11.3f}{wd:>13.3f}{pr:>10.3f}")
        lines += [
            "",
            f"Длина вектора документа: sqrt(1 + 0 + 1 + 4) = "
            f"{math.sqrt(sum(x[3] ** 2 for x in rows)):.3f}",
            f"Оценка документа (сумма произведений): {r['score']:.3f}",
        ]
        self.ex_text.delete("1.0", tk.END)
        self.ex_text.insert("1.0", "\n".join(lines))

    def on_export(self):
        """Сохраняет последний список результатов поиска в CSV."""
        if not self.results:
            messagebox.showwarning("Нет результатов", "Сначала выполните поиск")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV", "*.csv")]
        )
        if path:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(["rank", "score", "doc_id", "title", "year"])
                for r, (i, s) in enumerate(self.results, 1):
                    d = self.engine.docs[i]
                    w.writerow([r, f"{s:.6f}", d["id"], d["title"], d["year"]])
            self.status.set(f"Результаты сохранены: {path}")


def main():
    """Тело программы: создание главного окна и запуск цикла обработки событий."""
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
