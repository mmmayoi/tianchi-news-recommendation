# 天池 531842 · 新闻推荐

赛题地址：https://tianchi.aliyun.com/competition/entrance/531842

给每个用户一段历史点击序列，预测他最后一次点哪篇，提交 Top 5。

评分是 MRR@5：命中第 1 位得 1 分，第 2 位 0.5 分，第 5 位 0.2 分，没命中 0 分，所有人平均。

## 现在的进度

ItemCF 出来了，比热度好太多：

| 方案 | MRR@5 | HR@5 |
|---|---|---|
| 全局热度 Top5 | 0.0219 | 0.0538 |
| ItemCF 直接出 Top5 | 0.2184 | 0.3564 |

做了两个小改动：相似度里加了位置衰减（越靠后点的时间权重越低），以及给点得太杂的活跃用户做了惩罚。第二条有没有用还没单独验。

## 目录

```
.
├── code/
│   ├── 01_hot.py       热度基线
│   └── 02_itemcf.py    ItemCF，产出 i2i.pkl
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
```
