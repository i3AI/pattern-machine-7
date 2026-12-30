"""Exploratory check after inspection of primary outcomes."""
from run import *
n=active=0
loss=[]
for k,row in enumerate(json.loads((here/'results.json').read_text())):
    x,q=world(k)
    present=(x@q).std((1,2))>1e-9
    for g in groups(k)[1-k%2:4:2]:
        n+=len(g);active+=sum(present[g])
    g=groups(k)[10]
    loss.append(np.array(row['loss'])[g[present[g]]])
a=np.array([l.mean(0) for l in loss])
print(n-active,n,sum(map(len,loss)),100*(1-a[:,0:1]/a).mean(0))
