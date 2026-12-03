import pickle
import numpy as np
import pandas as pd

tr = pd.read_csv('data/train_click_log.csv').sort_values(['user_id', 'click_timestamp'])
hot_all = tr.click_article_id.value_counts().index.tolist()
ug = tr.groupby('user_id').apply(lambda g: list(zip(g.click_article_id, g.click_timestamp))).to_dict()
sim = pickle.load(open('i2i.pkl', 'rb'))

allu = list(ug.keys())
rng = np.random.RandomState(42)
vu = sorted(rng.choice(allu, int(len(allu) * 0.2), replace=False).tolist())


def score(pred, users, tag):
    mrr = h1 = h5 = nd = 0.0
    for u in users:
        lab = ug[u][-1][0]
        p = pred.get(u, [])
        if lab in p:
            k = p.index(lab) + 1
            h1 += (k == 1)
            h5 += (k <= 5)
            if k <= 5:
                mrr += 1.0 / k
                nd += 1.0 / np.log2(k + 1)
    n = len(users)
    print(tag, n, dict(mrr5=round(mrr / n, 6), hr1=round(h1 / n, 6),
                       hr5=round(h5 / n, 6), ndcg5=round(nd / n, 6)), flush=True)


score({u: hot_all[:5] for u in vu}, vu, 'HOT-top5')

cfp = {}
for u in vu:
    his = ug[u][:-1]
    aids = [a for a, _ in his]
    sc = {}
    for r, a in enumerate(reversed(aids[-10:])):
        for b, w in sim.get(a, {}).items():
            sc[b] = sc.get(b, 0) + w * 0.9 ** r
    for a in aids:
        sc.pop(a, None)
    cfp[u] = [a for a, _ in sorted(sc.items(), key=lambda x: -x[1])[:5]]
score(cfp, vu, 'ItemCF-top5')

# itemcf 召回池 K=75 的命中情况
cf75 = {}
for u in vu:
    his = ug[u][:-1]
    aids = [a for a, _ in his]
    sc = {}
    for r, a in enumerate(reversed(aids[-10:])):
        for b, w in sim.get(a, {}).items():
            sc[b] = sc.get(b, 0) + w * 0.9 ** r
    for a in aids:
        sc.pop(a, None)
    cf75[u] = [a for a, _ in sorted(sc.items(), key=lambda x: -x[1])[:75]]
hit = np.mean([1.0 if ug[u][-1][0] in cf75[u] else 0.0 for u in vu])
print('ItemCF recall hit@75', round(hit, 6))
pickle.dump(cf75, open('cf75.pkl', 'wb'))
