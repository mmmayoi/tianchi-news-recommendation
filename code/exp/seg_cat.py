import pickle, numpy as np, pandas as pd
tr = pd.read_csv('data/train_click_log.csv').sort_values(['user_id','click_timestamp'])
hot = tr.click_article_id.value_counts().index.tolist()
hottop10=set(hot[:10]); hottop100=set(hot[:100])
ug = tr.groupby('user_id').apply(lambda g: list(zip(g.click_article_id,g.click_timestamp))).to_dict()

u2=[u for u in ug if len(ug[u])==2]
u3=[u for u in ug if len(ug[u])>=3]
def stats(users,tag):
    lab=[ug[u][-1][0] for u in users]
    hit10=np.mean([l in hottop10 for l in lab])
    hit100=np.mean([l in hottop100 for l in lab])
    rep=np.mean([ug[u][-1][0] in [a for a,_ in ug[u][:-1]] for u in users])
    catcnt=[len(set(tr_cat.get(a,-1) for a,_ in ug[u])) for u in users]
    print('%s n=%6d 真值在热门top10=%.4f top100=%.4f 与历史重复=%.4f 平均品类数=%.2f'%(
        tag,len(users),hit10,hit100,rep,np.mean(catcnt)))

art=pd.read_csv('data/articles.csv').set_index('article_id')
tr_cat=art.category_id.to_dict()
stats(u2,'2click')
stats(u3,'>=3click')
