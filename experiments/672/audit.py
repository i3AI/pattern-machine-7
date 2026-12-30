import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.672.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    for d,w in enumerate((24,64)):
        X,C,B,order,A,O,D,F=m.world(k,w);v=r['data'][d]
        eq(order,v['order'])
        b=np.random.default_rng([672,k,w,2]);U=np.linalg.qr(b.normal(size=(6,4)))[0]
        eq(A,b.choice([-1,1],A.shape))
        signs=B[:,:,np.argsort(order)]-1.25;eq(F,signs[:,:,1:4])
        eq(D,sum(signs[:,:,i+1,None]*U[:,i]*s for i,s in enumerate([1,.65,.45])))
        eq(O,D*A[:,:,None]+signs[:,:,:1]*U[:,3]+.25*b.normal(size=D.shape))
        Z=B[:256].reshape(-1,12);R=np.corrcoef(Z[:-1].T,Z[1:].T)[:12,12:];np.fill_diagonal(R,0)
        delta=np.stack([((Z[:,i,None]-1.25)*O[:256].reshape(-1,6)*A[:256].reshape(-1,1)).mean(0) for i in range(12)])
        rank=np.stack([(delta**2).sum(1),(R**2).sum(1)]);eq(rank,v['rank'])
        picks=[*rank.argmax(1),np.random.default_rng([672,k,w,1]).integers(12),rank[0].argmax(),np.where(order==1)[0][0]]
        eq(v['picks'],picks)
        nets,heads,raw,true=m.make(k,w,picks)
        G=np.random.default_rng([672,k,w,3]).standard_normal((64,6))
        G/=np.sqrt((G*G).sum(1,keepdims=True))
        losses=[]
        for t,(x,c,y) in enumerate(zip(X,C,B)):
            target=c[np.arange(256)[:,None]+[2,8]*2,[0,0,1,1]]
            out={u:u.predict(x,t) for u in heads}
            idx=np.arange(4)[:,None]*64+np.arange(32)
            ar=np.c_[(x[idx]**2).mean(1),np.ones(4)];at=np.c_[F[t],np.ones(4)]
            if t<512:
                if t>=384:
                    for l,a in [(heads[u],(x[idx]@u.net.sender.w)**2) for u in heads]+[(raw,ar),(true,at)]:
                        if a.ndim==3:
                            # Use stored encoder values to keep arithmetic identical.
                            u=next(n for n in heads if heads[n] is l)
                            eq(a.mean(1),out[u][0][2][:,:6]);a=out[u][0][2]
                        l.update(a,np.sign(A[t,:,None]*O[t]-a@l.w))
                for u,l in out.items():u.update(t,x,l[0],target,y[:,picks[nets.index(u)],None],None)
                continue
            p=np.stack([out[u][0][2]@heads[u].w for u in nets]+[ar@raw.w,at@true.w,np.zeros((4,6))],1)
            policy=np.where(np.einsum('imc,gc->img',p,G)<0,-1,1)
            val=D[t]@G.T
            regret=2*abs(val[:,None])*(policy!=np.sign(val[:,None]))
            losses.append(regret)
            sc=np.zeros((7,8));sc[0]=regret.mean((0,2));sc[1]=np.mean((p-D[t,:,None])**2,(0,2))
            for j,u in enumerate(nets):
                a,now,pred,L=out[u]
                for l in (0,1):
                    for b0 in (0,1):
                        s=slice(b0*2,b0*2+2);sc[2+2*l+b0,j]=np.mean((pred[:,l,s]-target[:,s])**2)
                sc[6,j]=np.mean((a[3][:,0]-y[:,picks[j]])**2)
                for item in v['cases']:
                    if item['t']!=t:continue
                    i=item['i'];g=item['g'];q=i*64+31;ix=[q+2,q+8]
                    for key,z in dict(goal=G[g],x=x[q],current=c[q],future=x[ix],target=target[q],bank=y[i],ar=ar[i],at=at[i],P=p[i],D=D[t,i],act=policy[i,:,g],loss=regret[i,:,g]).items():eq(item[key],z)
                    o=item['io'][j]
                    for key,z in dict(z=a[0][q],a=a[2][i],slow=a[3][i,0],fast=pred[q],now=now[q],truth=x[ix]@u.net.sender.w).items():eq(o[key],z)
                    eq(o['latent'][0],L[0][q]);eq(o['latent'][1],L[3][q])
            sc[2:6,7]=1;eq(sc,H[d,t-512])
        eq(v['bygoal'],np.mean(losses,(0,1)))
        eq(v['cases'][1]['loss'][0],np.max(np.array(losses)[:,:,0]))
        cost.extend(H[d].mean(0))
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,3])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([672,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

