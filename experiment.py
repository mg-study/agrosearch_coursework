"""Эксперимент: сравнение методов поиска на коллекции Ag-valuate.

Использует функции программы agrosearch.py, поэтому результаты совпадают
с результатами, которые выдаёт приложение. Запуск: python experiment.py
Результат: results/results.json (время работы около 30-40 минут).
"""
import json, sys, time, os
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agrosearch as A

t0 = time.perf_counter()
docs = A.load_collection("data/grdc")
eng = A.Engine(docs)
prep_time = time.perf_counter() - t0
topics = A.load_topics("data/agvaluate/data", [d["id"] for d in docs])
train = [t for t in topics if not t["test"]]
test_idx = [i for i, t in enumerate(topics) if t["test"]]
P = {"k1": 1.2, "b": 0.75, "lsa_k": 300, "alpha": 0.6, "top_n": 20}
R = {"prep_time": prep_time, "n_topics": len(topics), "n_test": len(test_idx),
     "runs": {}, "mean": {}, "time_ms": {}, "build": {}}

# сетка веса гибрида на обучающих темах
R["alpha_grid"] = {}
for a in [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    res, _ = A.evaluate_method(eng, train, "Гибрид", "nlq", dict(P, alpha=a))
    R["alpha_grid"][a] = res["MAP"]
P["alpha"] = max(R["alpha_grid"], key=R["alpha_grid"].get)
R["alpha"] = P["alpha"]
print("alpha", R["alpha_grid"], P["alpha"], flush=True)

for m in A.METHODS:
    for f in ("kq", "nlq"):
        res, rows = A.evaluate_method(eng, topics, m, f, P)
        R["runs"][f"{m}|{f}"] = rows
        R["mean"][f"{m}|{f}"] = res
        R["time_ms"][f"{m}|{f}"] = res["time_ms"]
        print(m, f, {k: round(v, 3) for k, v in res.items()}, flush=True)
R["build"] = eng.build_time

# значимость отличий от BM25 (Уилкоксон, MAP, NLQ) и тестовые темы
R["signif"], R["test"] = {}, {}
base = [r["MAP"] for r in R["runs"]["BM25|nlq"]]
for m in A.METHODS:
    a = [r["MAP"] for r in R["runs"][f"{m}|nlq"]]
    R["test"][m] = {f: {k: float(np.mean([R["runs"][f"{m}|{f}"][i][k] for i in test_idx])) for k in A.METRICS}
                    for f in ("kq", "nlq")}
    if m != "BM25":
        R["signif"][m] = {"better": int(sum(x > y + 1e-9 for x, y in zip(a, base))),
                          "worse": int(sum(x < y - 1e-9 for x, y in zip(a, base))),
                          "p": float(stats.wilcoxon(a, base).pvalue)}
print(R["signif"])

# параметры BM25 (обучающие темы)
R["bm25_grid"] = {}
for k1 in [0.6, 0.9, 1.2, 1.5, 2.0]:
    for b in [0.3, 0.5, 0.75, 0.9]:
        res, _ = A.evaluate_method(eng, train, "BM25", "nlq", dict(P, k1=k1, b=b))
        R["bm25_grid"][f"{k1}|{b}"] = res["MAP"]
print("bm25 best", max(R["bm25_grid"], key=R["bm25_grid"].get), max(R["bm25_grid"].values()))

# число измерений LSA (все темы)
R["lsa_k"] = {}
for k in [50, 100, 200, 300, 500]:
    t1 = time.perf_counter()
    res, _ = A.evaluate_method(eng, topics, "LSA", "nlq", dict(P, lsa_k=k))
    R["lsa_k"][k] = {"MAP": res["MAP"], "build": eng.build_time.get(f"lsa_{k}")}
    print("lsa", k, R["lsa_k"][k], flush=True)

# размер фрагмента (BM25, все темы)
R["chunk"] = {}
for size in [100, 200, 400, 0]:
    if size == 0:   # документ целиком
        e2 = A.Engine(docs, chunk_size=10 ** 9)
    else:
        e2 = A.Engine(docs, chunk_size=size)
    res, _ = A.evaluate_method(e2, topics, "BM25", "nlq", P)
    R["chunk"][size] = res["MAP"]
    print("chunk", size, res["MAP"], flush=True)

# примеры: соседи слов Word2Vec и пример запроса
R["neighbours"] = {w: [(x, round(float(s), 3)) for x, s in eng.wv.most_similar(w, topn=5)]
                   for w in ["canola", "wheat", "nitrogen", "rust", "fallow", "sowing", "drought", "lupin"]
                   if w in eng.wv.key_to_index}
R["stats"] = {"docs": len(docs), "chunks": len(eng.chunks), "vocab_raw": len(eng.freq),
              "w2v_vocab": len(eng.wv.key_to_index), "words": int(sum(len(d["text"].split()) for d in docs))}
w2v = [r["MRR"] for r in R["runs"]["Word2Vec|kq"]]; bm = [r["MRR"] for r in R["runs"]["BM25|kq"]]
order = sorted(range(len(topics)), key=lambda i: w2v[i] - bm[i], reverse=True)[:6]
R["w2v_wins"] = [{"kq": topics[i]["kq"], "nlq": topics[i]["nlq"], "w2v": w2v[i], "bm25": bm[i]} for i in order]
R["topics"] = [{"id": t["id"], "kq": t["kq"], "nlq": t["nlq"], "test": t["test"]} for t in topics]
os.makedirs("results", exist_ok=True)
json.dump(R, open("results/results.json", "w"), ensure_ascii=False)
print("done", time.perf_counter() - t0)
