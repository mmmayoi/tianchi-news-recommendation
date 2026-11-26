import pickle
import numpy as np
import pandas as pd
import faiss
from collections import defaultdict

tr = pd.read_csv('data/train_click_log.csv').sort_values(['user_id', 'click_timestamp'])
te = pd.read_csv('data/testA_click_log.csv').sort_values(['user_id', 'click_timestamp'])
art = pd.read_csv('data/articles.csv').set_index('article_id')
emb = np.load('data/emb.npy').astype('float32')
sim = pickle.load(open('i2i.pkl', 'rb'))

ui = tr.groupby('user_id')['click_article_id'].apply(list).to_dict()
tu = te.groupby('user_id')['click_article_id'].apply(list).to_dict()

d = emb.shape[1]
idx = faiss.IndexFlatIP(d)
en = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
idx.add(en)

# 向量召回
us = list(tu.keys())
q = np.stack([en[its[-5:]].mean(0) for its in tu.values()]).astype('float32')
faiss.normalize_L2(q)
D, I = idx.search(q, 40)
emb_rec = {}
for u, its, ds, ids in zip(us, tu.values(), D, I):
    seen = set(its)
    emb_rec[u] = [(int(a), float(s)) for a, s in zip(ids, ds) if a not in seen][:25]

# 协同过滤
cf_rec = {}
for u, its in tu.items():
    sc = defaultdict(float)
    seen = set(its)
    for r, a in enumerate(reversed(its[-10:])):
        for b, w in sim.get(a, {}).items():
            if b not in seen:
                sc[b] += w * 0.9 ** r
    cf_rec[u] = sorted(sc.items(), key=lambda x: -x[1])[:25]

# 类目偏好
hot3 = tr[tr.click_timestamp > tr.click_timestamp.max() - 3 * 86400 * 1000]
cat_hot = hot3.groupby(['category_id', 'click_article_id']).size()
cat_top = {}
for c, g in cat_hot.groupby(level=0):
    cat_top[c] = g.sort_values(ascending=False).index[:15].tolist()

cat_rec = {}
for u, its in tu.items():
    cats = art.loc[its, 'category_id'].value_counts().index[:2]
    seen = set(its)
    r = []
    for c in cats:
        for a in cat_top.get(c, []):
            if a not in seen and a not in [x[0] for x in r]:
                r.append((a, 1.0 / (len(r) + 1)))
    cat_rec[u] = r[:15]

# 近3天热门
h3 = hot3.click_article_id.value_counts()
hot_rec = [(int(a), float(v)) for a, v in h3.items()][:10]

chs = {'cf': cf_rec, 'emb': emb_rec, 'cat': cat_rec}
merged = {}
for u, its in tu.items():
    s = defaultdict(float)
    for name, ch in chs.items():
        lst = ch.get(u, [])
        if not lst:
            continue
        lo = min(v for _, v in lst)
        hi = max(v for _, v in lst)
        for a, v in lst:
            s[a] += (v - lo) / (hi - lo + 1e-9)
    for a, v in hot_rec:
        if a not in its:
            s[a] += 0.01
    merged[u] = [a for a, _ in sorted(s.items(), key=lambda x: -x[1])[:75]]

pickle.dump(merged, open('cand.pkl', 'wb'))
pickle.dump({'cf': cf_rec, 'emb': emb_rec, 'cat': cat_rec, 'hot': hot_rec}, open('chs.pkl', 'wb'))
print('avg cand', np.mean([len(v) for v in merged.values()]))
