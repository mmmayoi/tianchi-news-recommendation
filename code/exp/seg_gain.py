import pickle, numpy as np, pandas as pd
tr = pd.read_csv('data/train_click_log.csv').sort_values(['user_id','click_timestamp'])
hot = tr.click_article_id.value_counts().index.tolist()
sim = pickle.load(open('i2i.pkl','rb'))
ug = tr.groupby('user_id').apply(lambda g: list(zip(g.click_article_id,g.click_timestamp))).to_dict()

# 和 ab200 用同一批人
rs=np.random.RandomState(42); allu=np.sort(tr.user_id.unique())
usel=set(rs.choice(allu,60000,replace=False).tolist())
sub=[u for u in allu if u in usel]
u3=[u for u in sub if len(ug[u])>=3]
rng=np.random.RandomState(42)
us=np.array(u3)          # 升序对齐
vu=set(rng.choice(us,int(len(us)*0.2),replace=False).tolist())
print('ab200 pool',len(u3),'ab200 val',len(vu))

def rec(u,K):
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

for K in (5,200):
    m=h=0.0; hit=0
    for u in vu:
        lab=ug[u][-1][0]; p=rec(u,K)
        if K==200:
            hit += (lab in p)
        else:
            if lab in p:
                i=p.index(lab)+1; m+=1.0/i; h+=1
    if K==200:
        print('ItemCF recall hit@200 on ab200 val = %.6f' % (hit/len(vu)))
    else:
        print('ItemCF-top5 on ab200 val: mrr5=%.6f hr5=%.6f' % (m/len(vu), h/len(vu)))
