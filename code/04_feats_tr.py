import pickle
import numpy as np
import pandas as pd
import faiss
from collections import defaultdict

tr = pd.read_csv('data/train_click_log.csv').sort_values(['user_id', 'click_timestamp'])
art = pd.read_csv('data/articles.csv').set_index('article_id')
emb = np.load('data/emb.npy').astype('float32')
sim = pickle.load(open('i2i.pkl', 'rb'))

# 20万用户全跑太慢，先抽6万个
NUSR = 60000
rs = np.random.RandomState(42)
allu = np.sort(tr.user_id.unique())
usel = set(rs.choice(allu, NUSR, replace=False).tolist())
tr = tr[tr.user_id.isin(usel)]

ug = tr.groupby('user_id').apply(lambda g: list(zip(g.click_article_id, g.click_timestamp))).to_dict()

# 文章侧的统计量，后面按 article_id 直接查表
MAXID = emb.shape[0]
iu = np.zeros(MAXID, np.float32)
ic = np.zeros(MAXID, np.float32)
ic3 = np.zeros(MAXID, np.float32)
tmax = tr.click_timestamp.max()

v = tr.click_article_id.value_counts()
ic[v.index.values] = v.values
v = tr.groupby('click_article_id').user_id.nunique()
iu[v.index.values] = v.values
h3 = tr[tr.click_timestamp > tmax - 3 * 86400 * 1000]
v = h3.click_article_id.value_counts()
ic3[v.index.values] = v.values

hot = tr.click_article_id.value_counts().index[:10].tolist()
# faiss 建内积索引，向量先归一化，这样内积就是余弦
en = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
fidx = faiss.IndexFlatIP(en.shape[1])
fidx.add(np.ascontiguousarray(en))

cat = art.category_id.values.astype(np.int32)
wc = art.words_count.values.astype(np.float32)
cts = art.created_at_ts.values.astype(np.float64)
NC = int(cat.max()) + 1

tr['c'] = tr.click_article_id.map(art.category_id)
cat_hot = tr.groupby(['c', 'click_article_id']).size()
cat_top = {}
for c, g in cat_hot.groupby(level=0):
    cat_top[c] = g.droplevel(0).sort_values(ascending=False).index[:15].tolist()

import time
T0 = time.time()
ulist = []
uvs = []
uvs_seen = {}
for u, his in ug.items():
    if len(his) < 3:
        continue
    aids = [a for a, _ in his[:-1]]
    aa = np.asarray(aids, dtype=np.int64)
    ulist.append(u)
    uvs.append(en[aa[-5:]].mean(0))
    uvs_seen[u] = set(aids)
Q = np.ascontiguousarray(np.asarray(uvs, dtype='float32'))
faiss.normalize_L2(Q)
DB, IB = fidx.search(Q, 60)
emb_all = {}
for i, u in enumerate(ulist):
    ss = uvs_seen[u]
    emb_all[u] = [(int(a), float(sv)) for a, sv in zip(IB[i], DB[i]) if a not in ss][:25]
print('emb batch', round(time.time() - T0, 1), flush=True)

rows = []
for u, his in ug.items():
    if len(his) < 3:
        continue
    lab = his[-1][0]
    his = his[:-1]
    aids = [a for a, _ in his]
    aa = np.asarray(aids, dtype=np.int64)
    tss = np.array([t for _, t in his], dtype=np.float64)
    lts = tss[-1]
    gaps = np.diff(tss) / 1000
    seen = set(aids)
    uv = en[aa[-5:]].mean(0)
    cc = cat[aa]
    cnt_cat = np.bincount(cc, minlength=NC).astype(np.float32)
    cats = set(cc.tolist())
    wcm = wc[aa].mean()

    # ItemCF 召回，只拿最近10次点过的，越近权重越高
    sc = defaultdict(float)
    for r, a in enumerate(reversed(aids[-10:])):
        d = sim.get(a)
        if not d:
            continue
        for b, w in d.items():
            sc[b] += w * 0.9 ** r
    cf = sorted(sc.items(), key=lambda x: -x[1])[:25]
    cfm = {a: (v, r) for r, (a, v) in enumerate(cf)}

    ec = emb_all[u]
    embm = {a: (v, r) for r, (a, v) in enumerate(ec)}

    s = defaultdict(float)
    for ch in (cf, ec):
        if not ch:
            continue
        lo = min(v for _, v in ch)
        hi = max(v for _, v in ch)
        for a, v in ch:
            s[a] += (v - lo) / (hi - lo + 1e-9)
    pref = np.argsort(-cnt_cat)[:2]
    for c in pref:
        for a in cat_top.get(int(c), []):
            if a not in seen:
                s[a] += 0.3
    # 热门那一路给个很小的常数，纯兜底用
    for a in hot:
        if a not in seen:
            s[a] += 0.01
    cand = [a for a, _ in sorted(s.items(), key=lambda x: -x[1])[:75]]
    inrec = 1.0 if lab in cand else 0.0
    if not inrec:
        # 答案没召回来也得放进去，不然训练时这个用户全是负样本
        cand = cand[:74] + [lab]

    ca = np.asarray(cand, dtype=np.int64)
    n = len(ca)
    cs = (en[aa[-10:]] @ en[ca].T).astype(np.float32)
    # 27个特征，下面一行一行往里填
    f = np.empty((n, 27), dtype=np.float32)
    f[:, 0] = u
    f[:, 1] = ca
    f[:, 2] = (ca == lab)
    f[:, 26] = inrec
    cfs = np.zeros(n, np.float32); cfr = np.full(n, 99, np.float32)
    efs = np.zeros(n, np.float32); efr = np.full(n, 99, np.float32)
    for i, a in enumerate(cand):
        t1 = cfm.get(a)
        if t1:
            cfs[i], cfr[i] = t1
        t2 = embm.get(a)
        if t2:
            efs[i], efr[i] = t2
    f[:, 3] = cfs
    f[:, 4] = cfr
    f[:, 5] = efs
    f[:, 6] = efr
    f[:, 7] = en[ca] @ uv.astype(np.float32)
    f[:, 8] = cs.mean(0)
    f[:, 9] = cs.max(0)
    f[:, 10] = len(his)
    f[:, 11] = len(seen)
    f[:, 12] = gaps.mean() if len(gaps) else 0
    f[:, 13] = gaps.std() if len(gaps) else 0
    f[:, 14] = (tmax - lts) / 86400000
    f[:, 15] = wc[ca]
    f[:, 16] = cat[ca]
    f[:, 17] = (lts - cts[ca]) / 3600000
    f[:, 18] = ic[ca]
    f[:, 19] = iu[ca]
    f[:, 20] = ic3[ca]
    ch = np.array([1.0 if c in cats else 0.0 for c in cat[ca]], np.float32)
    f[:, 21] = ch
    f[:, 22] = cnt_cat[cat[ca]] / len(aa)
    f[:, 23] = wc[ca] - wcm
    f[:, 24] = np.abs(wc[ca] - wcm)
    f[:, 25] = np.array([1.0 if a in seen else 0.0 for a in cand], np.float32)
    rows.append(f)
    if len(rows) % 2000 == 0:
        print('U', len(rows), round(time.time() - T0, 1), flush=True)

cols = ['uid', 'aid', 'label', 'cf_s', 'cf_r', 'emb_s', 'emb_r', 'emb_u', 'cos_m', 'cos_x',
        'n_clk', 'n_uniq', 'gap_m', 'gap_s', 'u_last', 'wc', 'cat', 'age_h',
        'ic', 'iu', 'ic3', 'cat_hit', 'cat_ratio', 'wc_d', 'wc_ad', 'seen', 'inrec']
df = pd.DataFrame(np.vstack(rows), columns=cols)
for c in ('uid', 'aid'):
    df[c] = df[c].astype(np.int32)
df.label = df.label.astype(np.int8)
df.to_parquet('feats_tr.parquet')
print(df.shape, df.uid.nunique(), int(df.label.sum()))
