import pickle
import numpy as np
import pandas as pd
import faiss

tr = pd.read_csv('data/train_click_log.csv').sort_values(['user_id', 'click_timestamp'])
te = pd.read_csv('data/testA_click_log.csv').sort_values(['user_id', 'click_timestamp'])
art = pd.read_csv('data/articles.csv').set_index('article_id')
emb = np.load('data/emb.npy').astype('float32')
cand = pickle.load(open('cand.pkl', 'rb'))
chs = pickle.load(open('chs.pkl', 'rb'))

# 测试集没有"最后一次点击"当答案，历史就是全部记录，所以跟train拼一起算统计量
allc = pd.concat([tr[['user_id', 'click_article_id', 'click_timestamp']],
                  te[['user_id', 'click_article_id', 'click_timestamp']]], ignore_index=True)
allc = allc.sort_values(['user_id', 'click_timestamp'])
ug = allc.groupby('user_id').apply(lambda g: list(zip(g.click_article_id, g.click_timestamp))).to_dict()

MAXID = emb.shape[0]
iu = np.zeros(MAXID, np.float32)
ic = np.zeros(MAXID, np.float32)
ic3 = np.zeros(MAXID, np.float32)
tmax = allc.click_timestamp.max()
v = allc.click_article_id.value_counts()
ic[v.index.values] = v.values
v = allc.groupby('click_article_id').user_id.nunique()
iu[v.index.values] = v.values
h3 = allc[allc.click_timestamp > tmax - 3 * 86400 * 1000]
v = h3.click_article_id.value_counts()
ic3[v.index.values] = v.values

en = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
cat = art.category_id.values.astype(np.int32)
wc = art.words_count.values.astype(np.float32)
cts = art.created_at_ts.values.astype(np.float64)
NC = int(cat.max()) + 1

# 召回结果转成 文章->(分数,名次) 的表，方便后面查
cfm = {u: {a: (v, r) for r, (a, v) in enumerate(l)} for u, l in chs['cf'].items()}
em = {u: {a: (v, r) for r, (a, v) in enumerate(l)} for u, l in chs['emb'].items()}

rows = []
for u, lst in cand.items():
    his = ug.get(u, [])
    if not his:
        continue
    aids = [a for a, _ in his]
    aa = np.asarray(aids, dtype=np.int64)
    tss = np.array([t for _, t in his], dtype=np.float64)
    lts = tss[-1]
    gaps = np.diff(tss) / 1000
    uv = en[aa[-5:]].mean(0)
    cc = cat[aa]
    cnt_cat = np.bincount(cc, minlength=NC).astype(np.float32)
    cats = set(cc.tolist())
    wcm = wc[aa].mean()
    seen = set(aids)

    ca = np.asarray(lst, dtype=np.int64)
    n = len(ca)
    cs = (en[aa[-10:]] @ en[ca].T).astype(np.float32)
    # 测试集少一列label，所以是26个特征
    f = np.empty((n, 26), dtype=np.float32)
    f[:, 0] = u
    f[:, 1] = ca
    cfs = np.zeros(n, np.float32); cfr = np.full(n, 99, np.float32)
    efs = np.zeros(n, np.float32); efr = np.full(n, 99, np.float32)
    cu, eu = cfm.get(u, {}), em.get(u, {})
    for i, a in enumerate(lst):
        t1 = cu.get(a)
        if t1:
            cfs[i], cfr[i] = t1
        t2 = eu.get(a)
        if t2:
            efs[i], efr[i] = t2
    f[:, 2] = cfs
    f[:, 3] = cfr
    f[:, 4] = efs
    f[:, 5] = efr
    f[:, 6] = en[ca] @ uv.astype(np.float32)
    f[:, 7] = cs.mean(0)
    f[:, 8] = cs.max(0)
    f[:, 9] = len(his)
    f[:, 10] = len(seen)
    f[:, 11] = gaps.mean() if len(gaps) else 0
    f[:, 12] = gaps.std() if len(gaps) else 0
    f[:, 13] = (tmax - lts) / 86400000
    f[:, 14] = wc[ca]
    f[:, 15] = cat[ca]
    f[:, 16] = (lts - cts[ca]) / 3600000
    f[:, 17] = ic[ca]
    f[:, 18] = iu[ca]
    f[:, 19] = ic3[ca]
    f[:, 20] = np.array([1.0 if c in cats else 0.0 for c in cat[ca]], np.float32)
    f[:, 21] = cnt_cat[cat[ca]] / len(aa)
    f[:, 22] = wc[ca] - wcm
    f[:, 23] = np.abs(wc[ca] - wcm)
    f[:, 24] = np.array([1.0 if a in seen else 0.0 for a in lst], np.float32)
    f[:, 25] = 0.0
    rows.append(f)

cols = ['uid', 'aid', 'cf_s', 'cf_r', 'emb_s', 'emb_r', 'emb_u', 'cos_m', 'cos_x',
        'n_clk', 'n_uniq', 'gap_m', 'gap_s', 'u_last', 'wc', 'cat', 'age_h',
        'ic', 'iu', 'ic3', 'cat_hit', 'cat_ratio', 'wc_d', 'wc_ad', 'seen', 'inrec']
df = pd.DataFrame(np.vstack(rows), columns=cols)
for c in ('uid', 'aid'):
    df[c] = df[c].astype(np.int32)
df.to_parquet('feats_te.parquet')
print(df.shape, df.uid.nunique(), round(df.groupby('uid').size().mean(), 2))
