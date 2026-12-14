# Why three inputs? Quick 5-fold check with a small decision tree (pump ON = result 1).
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
df = pd.read_csv("../data/cropdata_updated.csv")
y = (df.result == 1).astype(int)
cv = StratifiedKFold(5, shuffle=True, random_state=1)
for feats in (["MOI"], ["MOI", "temp", "humidity"]):
    acc = cross_val_score(DecisionTreeClassifier(max_depth=8, random_state=1), df[feats], y, cv=cv).mean()
    print(f"{' + '.join(feats):22s} accuracy {acc*100:.1f}%")
