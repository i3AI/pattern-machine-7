from pathlib import Path
from types import FunctionType
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
b=runpy.run_path(str(here.parent/'229/run.py'))
cluster=b['base']['old'](188)['cluster']
def refine(B,y):
    n=len(y);g=b['part'](y[:,None]);sizes=[2]
    while True:
        R=B@np.eye(g.max()+1)[g]
        D=np.abs(R[:,None]-R[None,:]).sum(-1).max(-1)/2
        D[g[:,None]!=g[None,:]]=1
        h=b['part'](cluster(D)[:,None])
        sizes.append(int(h.max()+1))
        if sizes[-1]==sizes[-2]:
            assert np.array_equal(h,g)
            return g,sizes
        g=h
def test(P,B,Y,opt,key):
    n=len(B);g,sizes=refine(B,Y[:,0]);rounds=len(sizes)-1
    ids=np.any(Y!=Y[np.unique(g,return_index=True)[1]][g],axis=0).astype(int)
    if key=='static':ids[:]=0
    bank=[g];checks=n
    if sizes[-1]<n and key!='static':checks+=n*len(ids)
    if ids.max():bank.append(np.arange(n))
    scorer=b['score']
    local=FunctionType(scorer.__code__,dict(scorer.__globals__,select=lambda y,k:(bank,ids,checks)))
    d=local(P,B,Y,opt,key)
    for k in ['scans','cost']:d[k]+=rounds*np.count_nonzero(B)
    d['pairs']+=rounds*n*(n-1)//2
    d['history']=sizes;d['compact']=((1-ids)*(sizes[-1]<n)).reshape(3,32).mean(1)
    return d
def run(seed,worlds):
    row=dict(seed=seed)
    for i,(name,P,g) in enumerate(worlds):
        B,Y,minimum=b['simulate'](np.random.default_rng([seed,i]),P,g)
        opt=Y
        for _ in range(6):opt=(P@opt).max(1)
        M={k:b['score'](P,B,Y,opt,k) for k in ['detail','universal','revised']}
        for k in ['two','static','trueTwo']:
            d=M[k]=test(P,P if k=='trueTwo' else B,Y,opt,k)
            ref=M['revised']
            d['pass']=bool(np.all(d['regret']<=ref['regret']+.005) and d['cost']<=1.10*ref['cost'] and d['stored']<=.75*ref['stored'])
        row[name]=dict(n=len(P),minimum=minimum,models=M,inputs=Y[:,b['demo']].T)
    return row
if __name__=='__main__':
    worlds=list(b['base']['worlds']())
    rows=[run(i,worlds) for i in range(13100,13120)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

