import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.695.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];old,new,G,D,mate,ix,bad,wrong=m.inputs(k)
    eq(bad,row['bad']);assert bad.sum()==4
    scores=np.load(m.here/'scores.npy')[k]
    eq(row['cost'],np.vstack([scores[:,mask].mean((0,1)) for mask in [np.ones(8,bool),~bad,bad]]))
    for a in row['tr']:
        q=np.array(a['start']);eq(q[0],.5+.5*np.array(a['w'])*a['donor']);eq(q[1],.5);eq(q[5],D[a['t'],ix]);eq(q[4:6],np.array(a['post'])[4:6])
    for inp,key,start in [(new,'maps',0),(old,'old',7)]:
        v,x,h,c,y=inp;eq(np.take_along_axis(v,x,axis=2),c)
        W=np.array(row[key]);K=W@W.transpose(0,1,3,2)
        for e in (row['data'] if not start else [row['orig']]):
            i=e.get('i',0);t=e.get('t',2248);l=ix[i];u=x[t,l]
            eq(e['x'],u);eq(e['actual'],v[t,l]);eq(e['y'],y[t,l])
            ll=0
            for j in range(t-8,t):
                a,b=x[j,l];loss=(K[:,:,a,b]-np.prod(c[j,l]))**2
                ll+=loss[:,0]-loss[:,1]
            q=1/(1+np.exp(-ll));eq(e['use'],q)
            if not start:
                for j,p in enumerate(q):
                    P=(1-p)*K[j,0]+p*K[j,1]+.1*np.eye(14)
                    eq(e['p'][j],np.clip(P[:,u]@np.linalg.solve(P[u][:,u]+np.diag(e['R']),y[t,l]),-1,1))
                eq(e['f'],.8*np.array(e['p']));eq(e['next'],v[t+1,l])
                a=v[t+1,l]@G[e['j']];eq(e['loss'],abs(a)-np.where(np.array(e['p'])@G[e['j']]>=0,1,-1)*a)
            mse=np.delete((np.array(e['p'])-v[t,l])**2,u,1).mean(1)
            eq(scores[(t-2248)//14,i,0,start:start+len(q)],mse)
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([695,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

