import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.679.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    data=m.world(k)
    for d,n in enumerate((8,24)):
        x,s,A,noise,a=[v[:,:n] for v in data]
        X=np.concatenate([x,m.filt(x,.25),m.filt(x,.03125)],2)
        rng=np.random.default_rng([679,k,2]);net=m.Population(k,n)
        G=np.random.default_rng([679,k,3]).normal(size=(64,24,2))[:,:n]
        G/=np.sqrt(np.sum(G*G,axis=(1,2),keepdims=True))
        rr=np.random.default_rng([679,k,n,4]);perm=np.stack([rr.permutation(n) for _ in (0,1)])
        row=r['data'][d];eq(perm,row['perms'])
        def state(j,h):
            return s[j[:,None],perm[0,(np.arange(n)+h)%n]]
        eq(row['rate'],a)
        base=[];net.trace(x[:256],a[0])
        if k==0:
            def filtered(change):
                h=np.zeros((n,8));z=.15/.85*np.exp(change);b=z/(1+z)
                for val in x[:256]:h=(1-b)*h+np.sqrt(b*(2-b))*val
                return h
            eq(net.d[0],(filtered(1e-5)-filtered(-1e-5))/2e-5)
        for t in range(384):
            j=256+t*136+np.arange(128)
            y=np.stack([noise[j+2]+A[j]*state(j,0)+A[j-6]*state(j-6,1),noise[j+8]+A[j+6]*state(j+6,0)+A[j]*state(j,1)],2)*A[j,:,None]
            tru=np.stack([state(j,0),state(j,1)],2)
            req=perm[0];valid=np.stack([req,np.roll(req,-1)],1)
            T=np.zeros((n,n),bool);np.put_along_axis(T,valid,True,axis=1)
            alpha=a[t//192]
            h,der=net.trace(x[j[0]:j[0]+136],alpha)
            w=np.zeros((128,7,n,24));w[:,:,:,:8]=h[:128];w[:,3]=X[j]
            eq(row['learned'][t],net.rate)
            err=abs(np.log(net.rate)-np.log(alpha));err[3]=0
            wrong=(net.rate>np.sqrt(.018))!=(alpha>np.sqrt(.018));wrong[3]=0
            eq(H[d,t,3],err.mean(1));eq(H[d,t,4],wrong.mean(1))
            z,p,C,probe=V=net.issue(w,T)
            assert np.all(C[5:].sum(2)==3) and np.all(net.active.sum(2)==2)
            eq(net.active[:5],np.broadcast_to(T,net.active[:5].shape))
            if t%32==0:eq(p,np.einsum('mts,mnsd->mtnd',z,net.W*net.active[:,:,:,None]))
            tr=tru.reshape(128,-1)@G.reshape(64,-1).T
            act=np.where(p.reshape(7,128,-1)@G.reshape(64,-1).T<0,-1,1)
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
                for name,val in dict(x=w[i],sensor=x[j[i]],goal=G[b],target=y[i],truth=tru[i],act=act[:,i,b],loss=loss[:,i,b],v=z[:,i],p=p[:,i],active=net.active,req=req).items():eq(item[name],val)
            sign=rng.choice([-1,1],(128,24))[:,:n]
            if k==0 and t%16==0:
                old=net.rate.copy()
                for i in (0,2,5):
                    g=np.zeros((128,n))
                    for reader,src in zip(*np.where(C[i])):
                        W=net.W[i,reader,src]
                        pred=p[i,:,reader].copy()
                        if not net.active[i,reader,src]:pred+=z[i,:,src,None]*W
                        diff=y[:,reader]-pred
                        delta=.1*sign[:,src,None]*W
                        g[:,src]+=.5*np.sum(diff**2-(diff-delta)**2,1)*sign[:,src]*10
                    g/=np.sqrt(np.maximum(1,C[i].sum(0)))
                    if i==2:g=np.roll(g,64,0)
                    dc=(der[:128,i]*net.S[i,:,:8]).sum(2)
                    ratio=old[i]/(1-old[i])*np.exp(np.clip((g*dc).mean(0)*.15,-.1,.1))
                    old[i]=np.clip(ratio/(1+ratio),.015,.8)
            net.learn(w,V,y,sign,t,der[:128])
            if k==0 and t%16==0:eq(net.rate,old)
        for i,end in enumerate([384,192,224,32]):
            eq(row['baseline'][i],np.mean(base[end-32:end]));cost.extend(H[d,end-32:end].mean(0))
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,1])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(2) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([679,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

