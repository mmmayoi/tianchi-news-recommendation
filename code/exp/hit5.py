import pickle, numpy as np, pandas as pd
tr = pd.read_csv('data/train_click_log.csv').sort_values(['user_id','click_timestamp'])
hot = tr.click_article_id.value_counts().index.tolist()
sim = pickle.load(open('i2i.pkl','rb'))
ug = tr.groupby('user_id').apply(lambda g: list(zip(g.click_article_id,g.click_timestamp))).to_dict()

# 4万用户, 不筛人, 只看 TopN 命中
rs = np.random.RandomState(7)
us = rs.choice(np.sort(tr.user_id.unique()), 40000, replace=False)

def rec(u, K):
    his = ug[u][:-1]; aids = [a for a,_ in his]; sc = {}
    for r,a in enumerate(reversed(aids[-10:])):
        for b,w in sim.get(a,{}).items(): sc[b] = sc.get(b,0) + w*0.9**r
    for a in aids: sc.pop(a,None)
    out = [a for a,_ in sorted(sc.items(), key=lambda x:-x[1])[:K]]
    if len(out) < K:
        for a in hot:
            if a not in out and a not in aids: out.append(a)
            if len(out) >= K: break
    return out

for K in (5, 153, 200):
    hit = 0
    for u in us:
        lab = ug[u][-1][0]
        if lab in rec(u,K): hit += 1
    print('K=%d hit rate = %.6f' % (K, hit/len(us)))
