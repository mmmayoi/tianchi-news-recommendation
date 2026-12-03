import pickle, numpy as np, pandas as pd
tr = pd.read_csv('data/train_click_log.csv').sort_values(['user_id','click_timestamp'])
hot = tr.click_article_id.value_counts().index.tolist()
sim = pickle.load(open('i2i.pkl','rb'))
ug = tr.groupby('user_id').apply(lambda g: list(zip(g.click_article_id,g.click_timestamp))).to_dict()

allu = sorted(ug.keys())
rng = np.random.RandomState(42)
vu = sorted(rng.choice(allu, int(len(allu)*0.2), replace=False).tolist())

bands = {'2': [], '3-5': [], '6-10': [], '11+': []}
for u in vu:
    n = len(ug[u])
    k = '2' if n==2 else ('3-5' if n<=5 else ('6-10' if n<=10 else '11+'))
    bands[k].append(u)

def rec(u, K=5):
    his = ug[u][:-1]
    aids=[a for a,_ in his]
    sc={}
    for r,a in enumerate(reversed(aids[-10:])):
        for b,w in sim.get(a,{}).items():
            sc[b]=sc.get(b,0)+w*0.9**r
    for a in aids: sc.pop(a,None)
    out=[a for a,_ in sorted(sc.items(),key=lambda x:-x[1])[:K]]
    if len(out)<K:
        for a in hot:
            if a not in out and a not in aids:
                out.append(a)
            if len(out)>=K: break
    return out

tot_u=0
for k,us in bands.items():
    mrr=hr5=hr1=0.0
    for u in us:
        lab=ug[u][-1][0]
        p=rec(u)
        if lab in p:
            i=p.index(lab)+1
            mrr+=1.0/i; hr5+=1; hr1+=(i==1)
    n=len(us); tot_u+=n
    print('band %-5s n=%5d ratio=%.4f mrr5=%.6f hr1=%.6f hr5=%.6f' % (k,n,n/len(vu),mrr/n,hr1/n,hr5/n), flush=True)

# 全部合起来
mrr=hr5=0.0
for u in vu:
    lab=ug[u][-1][0]; p=rec(u)
    if lab in p:
        i=p.index(lab)+1; mrr+=1.0/i; hr5+=1
print('ALL ItemCF-top5 n=%d mrr5=%.6f hr5=%.6f' % (len(vu), mrr/len(vu), hr5/len(vu)))
