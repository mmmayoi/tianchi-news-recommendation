import pandas as pd

tr = pd.read_csv('data/train_click_log.csv')
te = pd.read_csv('data/testA_click_log.csv')

hot = tr.click_article_id.value_counts().index[:5].tolist()

rows = []
for u in te.user_id.unique():
    rows.append([u] + hot)

sub = pd.DataFrame(rows, columns=['user_id'] + [f'article_{i}' for i in range(1, 6)])
sub.to_csv('sub_hot.csv', index=False)
print(sub.shape)
