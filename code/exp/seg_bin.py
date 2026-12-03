import pickle, numpy as np, pandas as pd
tr = pd.read_csv('data/train_click_log.csv').sort_values(['user_id','click_timestamp'])
hot = tr.click_article_id.value_counts().index.tolist()
sim = pickle.load(open('i2i.pkl','rb'))
ug = tr.groupby('user_id').apply(lambda g: list(zip(g.click_article_id,g.click_timestamp))).to_dict()

allu=sorted(ug.keys()); rng=np.random.RandomState(42)
vu=sorted(rng.choice(allu,int(len(allu)*0.2),replace=False).tolist())

def rec(u,K=5):
    his=ug[u][:-1]; aids=[a for a,_ in his]; sc={}
    for r,a in enumerate(reversed(aids[-10:])):
        for b,w in sim.get(a,{}).items(): sc[b]=sc.get(b,0)+w*0.9**r
    for a in aids: sc.pop(a,None)
    out=[a for a,_ in sorted(sc.items(),key=lambda x:-x[1])[:K]]
    if len(out)<K:
        for a in hot:
            if a not in out and a not in aids: out.append(a)
            if len(out)>=K: break
    return out

def mrr_of(users):
    m=h=0.0
    for u in users:
        lab=ug[u][-1][0]; p=rec(u)
        if lab in p:
            i=p.index(lab)+1; m+=1.0/i; h+=1
    return m/len(users), h/len(users)

u2=[u for u in vu if len(ug[u])==2]
u3=[u for u in vu if len(ug[u])>=3]
a=mrr_of(u2); b=mrr_of(u3); c=mrr_of(vu)
print('band2      n=%5d mrr=%.6f hr5=%.6f' % (len(u2),a[0],a[1]))
print('>=3 clicks n=%5d mrr=%.6f hr5=%.6f' % (len(u3),b[0],b[1]))
print('ALL        n=%5d mrr=%.6f hr5=%.6f' % (len(vu),c[0],c[1]))
print()
print('band2 share of val %.4f' % (len(u2)/len(vu)))
