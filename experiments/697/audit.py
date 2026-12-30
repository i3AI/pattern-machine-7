import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.697.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];group,mate,role,bias,(Z,Y,D),(z,y,d),G=m.world(k)
    eq(D.prod(1),1);eq(d.prod(1),-1)
    eq(mate[z[:,0]//4],z[:,1]//4);assert np.all(np.diff(np.sort(z//4,1),axis=1)>0)
    N=np.array(row['N']);eq(N[np.arange(128)[:,None],4*mate[np.arange(128)//4,None]+np.arange(4)],0)
    mu=np.bincount(Z.ravel(),Y.ravel())/(2+np.bincount(Z.ravel()));eq(mu,row['mu'])
    net=m.Net(k)
    for x,h in zip(Z.reshape(-1,128),Y.reshape(-1,128)):
        net.learn(x,h,mate[x[::2]//4]!=x[1::2]//4)
    eq(net.V,row['V']);links=net.links(group,role)
    H=np.load(m.here/'scores.npy')[k]
    for j,n in enumerate([8,1]):
        a=z[:,0];b=z[:,1:n+1];w=links[:,a[:,None],b]
        e=y[:,1:n+1]-mu[b];f=np.broadcast_to(e,w.shape).copy();f[6]=e[np.arange(len(e))-1]
        p=(1+np.clip(mu[a]+np.einsum('mni,mni->mn',w,f)/np.maximum(1,np.abs(w).sum(2)),-1,1))/2
        loss=(p-(y[:,0]>0))**2
        actual=y[:,0].reshape(128,16)@G.T
        act=np.where((2*p-1).reshape(9,128,16)@G.T>=0,1,-1)
        regret=abs(actual)-act*actual
        eq(H[j],np.stack([loss.reshape(9,128,16).mean(2),regret.mean(2)]))
        eq(row['cost'][4*j:4*j+4],np.stack([loss.mean(1),regret.mean((1,2)),loss[:,role[a]!=0].mean(1),loss[:,role[a]==0].mean(1)]))
        for rec in row['data'][j]:
            t=rec['t'];eq(rec['w'],w[:,t]);eq(rec['p'],p[:,t]);eq(rec['act'],act[:,t//16,0]);eq(rec['loss'],regret[:,t//16,0])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([697,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

