# 天池 531842 · 新闻推荐

赛题地址：https://tianchi.aliyun.com/competition/entrance/531842

给每个用户一段历史点击序列，预测他最后一次点哪篇，提交 Top 5。

评分是 MRR@5：命中第 1 位得 1 分，第 2 位 0.5 分，第 5 位 0.2 分，没命中 0 分，所有人平均。

## 现在的进度

召回做完，每路取 75 个，四路合起来人均 51 个候选。接着造特征，准备上 LightGBM 做精排。

每个 (用户, 候选文章) 一条样本，27 个特征，大概这么几类：

- 召回侧：哪一路来的、路内分数、路内名次
- 内容：embedding 余弦，和用户历史向量的相似度
- 用户侧：点击总数、去重文章数、最后一次点击距今天数
- 文章侧：字数、类目、年龄、类目热度、被点次数
- 交叉：用户点过这个类目没有、类目占比、字数差

训练集造了 264 万行，3.5 万个用户。

## 目录

```
.
├── code/
│   ├── 01_hot.py       热度基线
│   ├── 02_itemcf.py    ItemCF，产出 i2i.pkl
│   ├── 03_recall.py    四路召回融合，产出 cand.pkl
│   ├── 04_feats_tr.py  造训练特征
│   └── 05_feats_te.py  造测试特征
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
python 01_hot.py
python 02_itemcf.py
python 03_recall.py
python 04_feats_tr.py
python 05_feats_te.py
```
