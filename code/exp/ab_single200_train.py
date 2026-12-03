import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

df = pd.read_parquet('ab200.parquet')
cols = [c for c in df.columns if c not in ('uid', 'aid', 'label', 'inrec')]

us = df.uid.unique()
rng = np.random.RandomState(42)
vu = set(rng.choice(us, int(len(us) * 0.2), replace=False))
va = df[df.uid.isin(vu)].copy()
trn = df[~df.uid.isin(vu)]

pu = set(trn.loc[trn.label == 1, 'uid'])
trn = trn[trn.uid.isin(pu)]

p = dict(objective='binary', metric='auc', learning_rate=0.05, num_leaves=63,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
         min_data_in_leaf=100, verbose=-1, num_threads=3)
m = lgb.train(p, lgb.Dataset(trn[cols], trn.label), num_boost_round=2000,
              valid_sets=[lgb.Dataset(va[cols], va.label)],
              callbacks=[lgb.early_stopping(80), lgb.log_evaluation(400)])
print('iter', m.best_iteration, 'auc', roc_auc_score(va.label, m.predict(va[cols], num_iteration=m.best_iteration)))
va['p'] = m.predict(va[cols], num_iteration=m.best_iteration)


def ev(d, n_all, tag):
    mrr = hr1 = hr3 = hr5 = nd = 0.0
    for u, g in d.groupby('uid'):
        g = g.sort_values('p', ascending=False)
        hit = g[g.label == 1]
        if not len(hit):
            continue
        k = list(g.aid).index(hit.iloc[0].aid) + 1
        if k <= 5:
            mrr += 1.0 / k
            hr5 += 1
            nd += 1.0 / np.log2(k + 1)
        if k <= 3:
            hr3 += 1
        if k == 1:
            hr1 += 1
    print(tag, 'n_all', n_all,
          dict(mrr5=round(mrr / n_all, 6), hr1=round(hr1 / n_all, 6),
               hr3=round(hr3 / n_all, 6), hr5=round(hr5 / n_all, 6),
               ndcg5=round(nd / n_all, 6)))


nall = va.uid.nunique()
# 未召回的当0分, 分母用全部验证用户
va['_tl'] = (va.inrec == 0)
ev(va[va._tl == False], nall, 'STRICT(no inject, all users)')
ev(va[va.inrec > 0.5], va[va.inrec > 0.5].uid.nunique(), 'COND(recalled only)')
print('coverage', round(va[va.inrec > 0.5].uid.nunique() / nall, 4))

# 只看候选池里有没有答案
hh = va.groupby('uid').inrec.max()
print('recall_hit5(incl tail-fill)', round(hh.mean(), 6))

m.save_model('lgb_ab200.txt')

print('done')
