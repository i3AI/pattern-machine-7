import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.700.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];perm,mate,role,(Z,X,Y,_,_,D),(z,x,y,now,target,d),G=m.world(k)
    eq(D.prod(1),1);eq(d.prod(1),-1);eq(mate[z[:,0]],z[:,1])
    eq(np.array(row['N'])[np.arange(32),mate],0)
    eq(row['perm'],perm);eq(row['role'],role)
    net=m.Net(k,mate,perm)
    for j in range(0,len(Z),16):net.learn(Z[j:j+16],X[j:j+16],Y[j:j+16])
    eq(net.choice,row['choice'])
    dx=X[:,:,1:]*X[:,:,:-1];dy=Y[:,:,1:]*Y[:,:,:-1]
    for i in range(32):
        a,b=np.where(Z==i)
        eq(net.score[0,i],np.einsum('nt,nit->i',dy[a,b],dx[a]))
        eq(net.score[1,i],np.einsum('nt,nit->i',Y[a,b],X[a]))
    H=np.load(m.here/'scores.npy')[k]
    for j,n in enumerate([8,1]):
        p,_=net.predict(z[:,:n+1],x,y[:,:n+1],now)
        loss=(p-target)**2/4;act=np.where(p.reshape(8,128,16)@G.T>=0,1,-1)
        truth=target.reshape(128,16)@G.T;reg=abs(truth)-act*truth
        eq(H[j],np.stack([loss.reshape(8,128,16).mean(2),reg.mean(2)]))
        change=role[z[:,0]]!=0
        eq(row['cost'][4*j:4*j+4],np.stack([loss.mean(1),reg.mean((1,2)),loss[:,change].mean(1),loss[:,~change].mean(1)]))
        for e in row['data'][j]:
            i=e['t'];eq(e['answer'],target[i]);eq(e['act'],act[:,i//16,0]);eq(e['loss'],reg[:,i//16,0])
            for h,(ix,mu,v,w) in enumerate(e['details']):
                eq(ix,net.choice[h if h<4 else 0,z[i,:n+1]])
                raw=(x[i,ix[1:]]*e['y']).mean(1)
                eq(v,raw if h==6 else raw-mu[1:])
                q=np.clip(mu[0]+np.dot(v,w)/max(1,np.abs(w).sum()),-1,1)
                eq(e['p'][h],(1+q*now[i,ix[0]])/2)
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([700,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

