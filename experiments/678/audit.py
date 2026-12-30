import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.678.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    data=m.world(k)
    for d,n in enumerate((8,24)):
        x,s,A,noise,a=[v[:,:n] if v.ndim>1 else v[:n] for v in data]
        X=np.concatenate([x,m.filt(x,.25),m.filt(x,.03125)],2)
        rng=np.random.default_rng([678,k,2]);net=m.Population(k,n)
        G=np.random.default_rng([678,k,3]).normal(size=(64,24,2))[:,:n]
        G/=np.sqrt(np.sum(G*G,axis=(1,2),keepdims=True))
        rr=np.random.default_rng([678,k,n,4]);perm=np.stack([rr.permutation(n) for _ in (0,1)])
        row=r['data'][d];eq(perm,row['perms'])
        def state(j,h):
            return s[j[:,None],perm[(j[:,None]>=256+192*136).astype(int),(np.arange(n)+h)%n]]
        base=[]
        for t in range(384):
            j=256+t*136+np.arange(128)
            y=np.stack([noise[j+2]+A[j]*state(j,0)+A[j-6]*state(j-6,1),noise[j+8]+A[j+6]*state(j+6,0)+A[j]*state(j,1)],2)*A[j,:,None]
            tru=np.stack([state(j,0),state(j,1)],2)
            req=perm[t//192];valid=np.stack([req,np.roll(req,-1)],1)
            T=np.zeros((n,n),bool);np.put_along_axis(T,valid,True,axis=1)
            z,p,C,probe=V=net.issue(X[j],T)
            assert np.all(C[:4].sum(2)==3) and np.all(net.active[:4].sum(2)==2)
            assert np.array_equal(T,net.active[5]) and np.all(net.active[4])
            if t==128:locked=net.active[2].copy()
            if t>128:assert np.array_equal(locked,net.active[2])
            if t%32==0:eq(p,np.einsum('mts,mnsd->mtnd',z,net.W*net.active[:,:,:,None]))
            tr=tru.reshape(128,-1)@G.reshape(64,-1).T
            act=np.where(p.reshape(6,128,-1)@G.reshape(64,-1).T<0,-1,1)
            loss=2*abs(tr)*(act!=np.sign(tr))
            base.append(abs(tr).mean())
            eq(H[d,t,0],loss.mean((1,2)));eq(H[d,t,1],np.mean((p-tru)**2,(1,2,3)))
            eq(H[d,t,2],(T&~net.active).sum((1,2))/(2*n))
            if t%192==160:worst=0
            if t%192>=160:worst=max(worst,loss[0].max())
            if t%192==191:eq(worst,row['cases'][2*(t//192)+1]['loss'][0])
            for item in row['cases']:
                if t!=item['t']:continue
                i=item['j'];b=item['g']
                for name,val in dict(x=X[j[i]],goal=G[b],target=y[i],truth=tru[i],act=act[:,i,b],loss=loss[:,i,b],v=z[:,i],p=p[:,i],active=net.active,req=req).items():eq(item[name],val)
            sign=rng.choice([-1,1],(128,24))[:,:n]
            if k==0 and t%16==0:
                old=net.S.copy();utility=net.score[0].copy()
                for i in range(6):
                    g=np.zeros((128,n))
                    for reader,src in zip(*np.where(C[i])):
                        w=net.W[i,reader,src];msg=z[i,:,src,None]*w
                        without=p[i,:,reader]-msg if net.active[i,reader,src] else p[i,:,reader]
                        err=y[:,reader]-without-msg
                        if i==0:utility[reader,src]=.75*utility[reader,src]+.125*((y[:,reader]-without)**2-err**2).sum(1).mean()
                        delta=.1*sign[:,src,None]*w
                        g[:,src]+=.5*(err**2-(err-delta)**2).sum(1)*sign[:,src]*10
                    g/=np.sqrt(np.maximum(1,C[i].sum(0)))
                    ds=.04*(g[:,:,None]*X[j]).mean(0)
                    old[i]+=ds/np.maximum(1,np.linalg.norm(ds,axis=1,keepdims=True)/.2)
                old/=np.linalg.norm(old,axis=2,keepdims=True)
            net.learn(X[j],V,y,sign,t)
            if k==0 and t%16==0:eq(net.S,old);eq(net.score[0],utility)
        for i,end in enumerate([384,192,224,32]):
            eq(row['baseline'][i],np.mean(base[end-32:end]));cost.extend(H[d,end-32:end].mean(0))
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,2])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(2) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([678,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

