import pickle, numpy as np, pandas as pd
tr = pd.read_csv('data/train_click_log.csv').sort_values(['user_id','click_timestamp'])
hot = tr.click_article_id.value_counts().index.tolist()
sim = pickle.load(open('i2i.pkl','rb'))
ug = tr.groupby('user_id').apply(lambda g: list(zip(g.click_article_id,g.click_timestamp))).to_dict()

rng=np.random.RandomState(7)
allu=sorted(ug.keys())
vu=rng.choice(allu,40000,replace=False)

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

# 按"历史长度"分桶, 这才是 testA 的真实维度
g={2:[],3:[]}
for u in vu:
    h=len(ug[u])-1
    if h==2: g[2].append(u)
    elif h>=3: g[3].append(u)

res={}
for k,us in g.items():
    m=h5=0.0; hit200=0
    for u in us:
        lab=ug[u][-1][0]
        p5=rec(u,5); p200=rec(u,200)
        if lab in p5:
            i=p5.index(lab)+1; m+=1.0/i; h5+=1
        hit200 += (lab in p200)
    n=len(us); res[k]=(m/n,h5/n,hit200/n,n)
    print('hist==%s n=%6d  mrr5=%.6f hr5=%.6f hit@200=%.6f'%(k,n,m/n,h5/n,hit200/n))

w2=0.23652; w3=1-w2
est=w2*res[2][0]+w3*res[3][0]
esth=w2*res[2][1]+w3*res[3][1]
estc=w2*res[2][2]+w3*res[3][2]
print()
print('按 testA 用户构成加权(hist2 %.2f%%): ItemCF-top5 mrr5=%.6f hr5=%.6f hit@200=%.6f'%(w2*100,est,esth,estc))
