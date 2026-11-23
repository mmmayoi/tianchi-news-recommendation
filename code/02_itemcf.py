import math
import pickle
import pandas as pd
from collections import defaultdict

tr = pd.read_csv('data/train_click_log.csv').sort_values(['user_id', 'click_timestamp'])
te = pd.read_csv('data/testA_click_log.csv').sort_values(['user_id', 'click_timestamp'])

ui = tr.groupby('user_id')['click_article_id'].apply(list).to_dict()
tu = te.groupby('user_id')['click_article_id'].apply(list).to_dict()

co = defaultdict(float)
cnt = defaultdict(int)
for u, its in ui.items():
    n = len(its)
    for i, a in enumerate(its):
        cnt[a] += 1
        for j in range(i + 1, n):
            b = its[j]
            w = 0.7 ** (j - i) / math.log(1 + n)
            co[(a, b)] += w
            co[(b, a)] += w

sim = defaultdict(dict)
for (a, b), w in co.items():
    sim[a][b] = w / math.sqrt(cnt[a] * cnt[b])
for a in sim:
    sim[a] = dict(sorted(sim[a].items(), key=lambda x: -x[1])[:50])
pickle.dump(sim, open('i2i.pkl', 'wb'))

rec = {}
for u, its in tu.items():
    sc = defaultdict(float)
    seen = set(its)
    for r, a in enumerate(reversed(its[-10:])):
        for b, w in sim.get(a, {}).items():
            if b not in seen:
                sc[b] += w * 0.9 ** r
    rec[u] = [a for a, _ in sorted(sc.items(), key=lambda x: -x[1])[:5]]

hot = tr.click_article_id.value_counts().index.tolist()
rows = []
for u in te.user_id.unique():
    r = rec.get(u, [])
    for a in hot:
        if len(r) >= 5:
            break
        if a not in r:
            r.append(a)
    rows.append([u] + r[:5])

pd.DataFrame(rows, columns=['user_id'] + [f'article_{i}' for i in range(1, 6)]).to_csv('sub_cf.csv', index=False)
print(len(rows))
