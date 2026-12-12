# Расчёт нейросетевых моделей Sentence-BERT и E5 на коллекции Ag-valuate.
# Выполняется в Google Colab (GPU NVIDIA T4) после загрузки коллекции и
# функций программы AgroSearch (приложение А): load_collection, load_topics,
# Engine, tokenize, bm25_score, aggregate_maxp, minmax, evaluate_ranking.
import os
import json
import time
import numpy as np
import torch
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer

CACHE = "/content/cache"
os.makedirs(CACHE, exist_ok=True)
docs = load_collection("grdc")
engine = Engine(docs)
topics = load_topics("agvaluate/data", [d["id"] for d in docs])
ids = [d["id"] for d in docs]
P = {"k1": 1.2, "b": 0.75, "lsa_k": 300, "alpha": 0.6}
engine.ensure("BM25", P)
bm25_index = engine.idx["bm25_1.2_0.75"]
device = "cuda" if torch.cuda.is_available() else "cpu"

# модель: (имя в библиотеке, префикс запроса, префикс фрагмента)
MODELS = {
    "Sentence-BERT": ("sentence-transformers/all-MiniLM-L6-v2", "", ""),
    "E5": ("intfloat/e5-small-v2", "query: ", "passage: "),
}
S, TIME, ENC_TIME = {}, {}, {}


def bm25_doc_scores(query):
    """Оценки документов методом BM25 (максимум по фрагментам)."""
    s = bm25_score(bm25_index, tokenize(query, True))
    return aggregate_maxp(s, engine.owner, len(docs))


def metrics_of(score_lists, idx=None):
    """Средние метрики по темам; idx - номера тем (по умолчанию все)."""
    idx = range(len(topics)) if idx is None else idx
    rows = []
    for i in idx:
        ranking = [ids[j] for j in np.argsort(-score_lists[i])[:1000]]
        rows.append(evaluate_ranking(ranking, topics[i]["qrels"]))
    return {m: float(np.mean([r[m] for r in rows])) for m in METRICS}, rows


def encode_collection(name):
    """Векторы всех фрагментов коллекции (с сохранением в файл)."""
    model_name, q_pref, p_pref = MODELS[name]
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = 256
    if device == "cuda":
        model.half()
    path = f"{CACHE}/{name}.npy"
    if os.path.exists(path):
        return model, np.load(path)
    order = np.argsort([len(c) for c in engine.chunks])
    texts = [p_pref + engine.chunks[i] for i in order]
    t0 = time.perf_counter()
    e_sorted = model.encode(texts, batch_size=128, normalize_embeddings=True,
                            show_progress_bar=True, convert_to_numpy=True)
    ENC_TIME[name] = time.perf_counter() - t0
    E = np.empty_like(e_sorted)
    E[order] = e_sorted
    E = E.astype(np.float32)
    np.save(path, E)
    return model, E


def dense_scores(name, model, E):
    """Оценки документов нейросетевой моделью для всех тем."""
    q_pref = MODELS[name][1]
    for field in ["nlq", "kq"]:
        res, t0 = [], time.perf_counter()
        for t in topics:
            q = model.encode([q_pref + t[field]], normalize_embeddings=True,
                             convert_to_numpy=True)[0].astype(np.float32)
            res.append(aggregate_maxp(E @ q, engine.owner, len(docs)))
        TIME[(name, field)] = 1000 * (time.perf_counter() - t0) / len(topics)
        S[(name, field)] = res


for field in ["nlq", "kq"]:
    t0 = time.perf_counter()
    S[("BM25", field)] = [bm25_doc_scores(t[field]) for t in topics]
    TIME[("BM25", field)] = 1000 * (time.perf_counter() - t0) / len(topics)

for name in MODELS:
    model, E = encode_collection(name)
    dense_scores(name, model, E)
    del model, E
    torch.cuda.empty_cache()

# гибриды: вес BM25 подбирается по вопросам NLQ на обучающих темах
train_idx = [i for i, t in enumerate(topics) if not t["test"]]
test_idx = [i for i, t in enumerate(topics) if t["test"]]
ALPHA = {}
for name in MODELS:
    grid = {}
    for a in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        comb = [a * minmax(b) + (1 - a) * minmax(d)
                for b, d in zip(S[("BM25", "nlq")], S[(name, "nlq")])]
        grid[a] = metrics_of(comb, train_idx)[0]["MAP"]
    a = ALPHA[name] = max(grid, key=grid.get)
    for field in ["nlq", "kq"]:
        S[("BM25+" + name, field)] = [
            a * minmax(b) + (1 - a) * minmax(d)
            for b, d in zip(S[("BM25", field)], S[(name, field)])]
        TIME[("BM25+" + name, field)] = (TIME[("BM25", field)]
                                         + TIME[(name, field)])

# итоговые метрики, проверка на тестовых темах и критерий Уилкоксона
methods = ["BM25", "Sentence-BERT", "E5", "BM25+Sentence-BERT", "BM25+E5"]
RESULTS = {"all": {}, "test": {}, "signif": {}, "alpha": ALPHA,
           "encode_sec": ENC_TIME}
AP = {}
for field in ["nlq", "kq"]:
    for m in methods:
        res, per = metrics_of(S[(m, field)])
        AP[(m, field)] = np.array([r["MAP"] for r in per])
        RESULTS["all"][f"{m}|{field}"] = {**res, "time_ms": TIME[(m, field)]}
        RESULTS["test"][f"{m}|{field}"] = metrics_of(S[(m, field)],
                                                     test_idx)[0]["MAP"]
base = AP[("BM25", "nlq")]
for m in methods[1:]:
    a = AP[(m, "nlq")]
    RESULTS["signif"][m] = {"better": int((a > base).sum()),
                            "worse": int((a < base).sum()),
                            "p": float(wilcoxon(a, base).pvalue)}
json.dump(RESULTS, open("neural_results.json", "w"), indent=1)
for k, v in RESULTS["all"].items():
    print(f"{k:24s} MAP = {v['MAP']:.3f}  nDCG@10 = {v['nDCG@10']:.3f}")
