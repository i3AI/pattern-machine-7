import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.699.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];grp,mate,role,bias,(Z,X,Y,D),(z,x,y,d),G=m.world(k)
    eq(D.prod(1),1);eq(d.prod(1),-1);eq(mate[z[:,0]],z[:,1])
    eq(np.array(row['N'])[np.arange(32),mate],0)
    V=np.array(row['base']);U=np.array(row['upper'])
    mu=np.diag(V[:32]@V[32:].T)
    H=np.load(m.here/'scores.npy')[k]
    for j,n in enumerate([8,1]):
        a=z[:,0];b=z[:,1:n+1]
        W=(U@U.T)[a[:,None],b];T=y[:,0,-1]
        v=(x[:,1:n+1]*y[:,1:n+1]).sum(2)/4-mu[b]
        p=x[:,0,-1]*np.clip(mu[a]+np.einsum('ij,ij->i',v,W)/np.maximum(1,abs(W).sum(1)),-1,1)
        loss=(p-T)**2/4
        eq(H[j,0,0],loss.reshape(128,16).mean(1))
        score=T.reshape(128,16)@G.T;reg=abs(score)-np.where(p.reshape(128,16)@G.T>=0,1,-1)*score
        eq(H[j,1,0],reg.mean(1));eq(H[j].mean(2),row['cost'][4*j:4*j+2])
        eq([loss[role[a]!=0].mean(),loss[role[a]==0].mean()],np.array(row['cost'])[4*j+2:4*j+4,0])
        for e in row['data'][j]:
            i=e['t'];eq(e['w'][0],W[i]);eq(e['e'][0],v[i]);eq(e['answer'],T[i])
            weights=np.array(e['w']);prediction=np.array(e['base'])+(weights*e['e']).sum(1)/np.maximum(1,abs(weights).sum(1))
            eq(e['p'],(1+e['now']*prediction.clip(-1,1))/2)
            goal=np.array(e['goal']);q=goal@e['truth']
            eq(e['loss'],abs(q)-np.where(np.array(e['allp'])@goal>=0,1,-1)*q)
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([699,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

