# 天池 531842 · 新闻推荐

赛题地址：https://tianchi.aliyun.com/competition/entrance/531842

给每个用户一段历史点击序列，预测他最后一次点哪篇，提交 Top 5。

评分是 MRR@5：命中第 1 位得 1 分，第 2 位 0.5 分，第 5 位 0.2 分，没命中 0 分，所有人平均。

## 结果

验证集做法：train 里按用户 8:2 切，验证用户最后一次点击当答案，前面几次当历史。
分母是全部验证用户，答案没被召回也算 0 分。

| 方案 | MRR@5 | HR@5 | NDCG@5 |
|---|---|---|---|
| 全局热度 Top5 | 0.0219 | 0.0538 | 0.0296 |
| ItemCF 直接出 Top5（不过模型） | 0.2184 | 0.3564 | 0.2526 |
| 四路召回 + LGB，K=75 | 0.2726 | 0.4428 | 0.3148 |

LGB 早停在 887 轮，AUC 0.973。提交文件已经按 5 万用户 × 6 列写出来了。

## 目录

```
.
├── code/
│   ├── 01_hot.py       热度基线
│   ├── 02_itemcf.py    ItemCF，产出 i2i.pkl
│   ├── 03_recall.py    四路召回融合，产出 cand.pkl
│   ├── 04_feats_tr.py  造训练特征
│   ├── 05_feats_te.py  造测试特征
│   └── 06_train.py     LGB 训练 + 评估 + 出提交文件
├── results/logs/       各步骤运行日志
├── submissions/submission.csv
├── requirements.txt
└── data/               自己下，不进仓库
```

## 数据

四个文件放 `data/` 下：

| 文件 | 大小 |
|---|---|
| `train_click_log.csv` | 20 万用户 / 111 万次点击 |
| `testA_click_log.csv` | 5 万用户 / 51.8 万次点击 |
| `articles.csv` | 36.4 万篇文章 |
| `articles_emb.csv` | 36.4 万 × 250 维，约 973MB |

数据太大，赛题也有条款，所以不放进仓库。

## 怎么跑

```bash
pip install -r requirements.txt
cd code
python 01_hot.py         # 先确认数据能读
python 02_itemcf.py      # 算相似度，出 i2i.pkl
python 03_recall.py      # 召回，出 cand.pkl
python 04_feats_tr.py    # 训练特征
python 05_feats_te.py    # 测试特征
python 06_train.py       # 训练 + 评估 + 写 submission.csv
```
