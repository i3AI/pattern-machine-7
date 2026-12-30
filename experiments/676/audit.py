import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.676.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    for d,w in enumerate([12,48]):
        X,Y,D,B,A=m.world(k,w);v=r['data'][d]
        assert (A[:384]==0).tolist()==B[:384].tolist() and np.all(abs(A[384:])==1)
        if k==0:
            rng=np.random.default_rng([676,k,w]);n=512*265
            s=rng.normal(size=(n,w));M=np.linalg.qr(rng.normal(size=(w,w)))[0]
            U=np.linalg.qr(rng.normal(size=(3,2)))[0]
            idx=np.arange(512)[:,None]*264+512+np.arange(256)
            f=s[:,:2].copy();q=np.array([.4,.05]);f*=np.sqrt(q*(2-q))
            for t in range(1,n):f[t]+=(1-q)*f[t-1]
            eq(D,(f[idx][...,None]*U.T).reshape(D.shape))
            eq(B,(f[idx,0]>0)&(f[idx,1]<0))
            a=rng.choice([-1,1],n);a[(np.arange(n)<512+384*264)&(f[:,0]>0)&(f[:,1]<0)]=0
            eq(A,a[idx])
            z=.3*rng.normal(size=(n,3))
            for j,h in enumerate([2,8]):
                z[h:]+=(a[:-h]*f[:-h,j])[:,None]*U[:,j]
            eq(Y[:,:,2:],a[idx,None]*np.concatenate([z[idx+2],z[idx+8]],2))
            eq(X[:,:,:w]@M.T[:,:2],s[idx,:2])
            for j,h in enumerate([2,8]):eq(Y[:,:-h,j],X[:,h:,j])
        G=np.random.default_rng([676,k,w,3]).normal(size=(64,6));G/=np.linalg.norm(G,axis=1,keepdims=True)
        nets=m.build(k,w);rng=np.random.default_rng([676,k,w,2])
        worst=0;baseline=0
        for t,(x,y,z,b,act) in enumerate(zip(X,Y,D,B,A)):
            sign=rng.choice([-1,1],(256,4));perm=rng.permutation(256)
            V=[u.issue(x,sign) for u in nets]
            pred=np.stack([a[2] for a in V],1)
            sc=np.zeros((5,7));sc[0]=np.mean((pred[:,:,:2]-y[:,None,:2])**2,(0,2))
            e=np.square(pred[:,:,2:]-z[:,None]).mean(2);sc[1]=e.mean(0)
            if t<384:
                mask=np.ones_like(y);mask[:,2:]=((act!=0)&(t>=64))[:,None]
                for i,(u,o) in enumerate(zip(nets,V)):
                    if i==0:
                        l=u.S.copy();c=u.R.copy();err=(y-o[2])*mask
                        noise=.1*sign@c*mask
                        credit=(err*noise-.5*noise*noise).sum(1)[:,None]*sign/.1
                        def delta(g):
                            g=g*.04/256
                            return g*min(1,.2/max(1e-12,np.linalg.norm(g)))
                        l+=delta(x.T@credit);l/=np.linalg.norm(l,axis=0)
                        c+=delta(o[1].T@err)
                    u.learn(o,y,mask,sign,perm)
                    if i==0:eq(l,u.S);eq(c,u.R)
            else:
                score=z@G.T;pick=np.where(pred[:,:,2:]@G.T<0,-1,1)
                loss=2*abs(score[:,None])*(pick!=np.sign(score[:,None]))
                sc[2]=loss.mean((0,2));sc[3]=loss[b].sum((0,2))/64;sc[4]=e[b].sum(0)
                baseline+=abs(score[b]).sum()/64
                if b.any():worst=max(worst,loss[b,0].max())
                for item in v['cases']:
                    if t!=item['t']:continue
                    j=item['j'];g=item['g'];assert b[j]
                    for key,val in dict(x=x[j],y=y[j],D=z[j],action=act[j],goal=G[g],p=pred[j],pick=pick[j,:,g],loss=loss[j,:,g]).items():eq(item[key],val)
                    for zz,o in zip(item['z'],V):eq(zz,o[1][j])
            eq(sc,H[d,t])
        eq(v['S'],nets[0].S);eq(v['R'],nets[0].R);eq(worst,v['cases'][1]['loss'][0])
        n=B[384:].sum();assert n==v['count'];eq(v['constant'],baseline/n);eq(v['zero'],(Y[352:384,:,:2]**2).mean())
        h=H[d];cost.extend([*h[384:,3:].sum(0)/n,h[384:,2].mean(0),h[384:,1].mean(0),h[48:64,0].mean(0),h[352:384,0].mean(0),h[384:,0].mean(0)])
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,2])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([676,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

