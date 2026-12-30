"""Post hoc: hold a trained snapshot fixed, then exchange only the read labels."""
import numpy as np,json
from run import data,assignments,Compose,here

def replay(seed):
    x,pair,E,a,G,U,lag=data(seed)
    detected=assignments(x)
    Q=np.linalg.qr(np.random.default_rng([seed,330]).normal(size=(2,8,6)))[0]
    labels=[detected,pair]
    scores=[];sizes=[]
    for label in labels:
        m=Compose(Q,'shared')
        tiny=[]
        for t in range(0,49153,64):
            m.prepare()
            if t>=128:
                ix=np.arange(t-80,t-16)
                y=(a[ix,None,None]*G[ix[:,None]+np.arange(1,17)]).reshape(-1,32)
                m.update(x[:,ix],label[ix],x[:,ix+1],y)
                if (label[ix]==3).any():tiny.append(int((label[ix]==3).sum()))
            if t<49152:m.observe(x[:,t:t+64],label[t:t+64])
        sizes.append(tiny)
        ix=np.arange(t,t+2048)
        value=(E[ix]*U[ix]).sum(1)
        row=[]
        for query in labels:
            _,_,f=m.read(x[:,ix],query[ix])
            pick=np.where((f*U[ix]).sum(1)>=0,1,-1)
            row.append(float(np.mean(abs(value)-pick*value)))
        scores.append(row)
    return dict(seed=seed,loss=scores,false_group_sizes=sizes[0])
if __name__=='__main__':
    source=json.loads((here/'results.json').read_text())
    rows=[replay(r['seed']) for r in source]
    L=np.stack([r['loss'] for r in rows])
    assert np.allclose(L[:,[0,1],[0,1]],np.array([r['frozen'] for r in source])[:,:2,0])
    sz=sum([r['false_group_sizes'] for r in rows],[])
    print(L.mean(0),len(sz),np.median(sz),max(sz))
    (here/'diagnostic.json').write_text(json.dumps(rows))
