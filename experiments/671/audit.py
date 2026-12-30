import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.671.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    for d,w in enumerate((24,64)):
        X,C,B,order=m.world(k,w);v=r['data'][d]
        eq(order,v['order'])
        flags=B.reshape(-1,12)[:,np.argsort(order)]>1
        assert not flags[:3072,:2].all(1).any() and flags[3072:,:2].all()
        eq(np.abs(C[:,:256,2]).reshape(-1,64)[:,0],.5+flags[:,0])
        x=B[:256].reshape(-1,12)
        R=np.corrcoef(x[:-1].T,x[1:].T)[:12,12:]
        rr=R.copy();np.fill_diagonal(rr,0)
        rank=np.array([(rr**2).sum(1),np.diag(R),(np.diff(x,axis=0)**2).mean(0)])
        eq(v['rank'],rank)
        picks=[*rank.argmax(1),np.random.default_rng([671,k,w,1]).integers(12),rank[0].argmax(),int(np.where(order==0)[0][0])]
        eq(picks,v['picks'])
        nets,raw=m.make(k,w,picks)
        assert nets[4].net.i==4
        for t,(x,c,y) in enumerate(zip(X,C,B)):
            target=c[np.arange(256)[:,None]+[2,8]*2,[0,0,1,1]]
            q=c[4:260,2:3];rp=x[:256]@raw.w
            pred={u:u.predict(x,t) for u in set(nets)}
            sc=np.zeros((6,7))
            for i,u in enumerate(nets):
                a,now,p,L=pred[u]
                for l in [0,1]:
                    for b in [0,1]:
                        s=slice(2*b,2*b+2)
                        sc[2*l+b,i]=np.mean((target[:,s]-p[:,l,s])**2)
                        sc[2*l+b,6]=np.mean(target[:,s]**2)
                if t>=256:sc[4,i]=np.mean((a[3][:,0]-y[:,picks[i]])**2)
                if t>=512:sc[5,i]=np.mean((a[4]-q)**2)
                if t>=512 and i==0:
                    if t%128==0:worst=0
                    worst=max(worst,((a[4]-q)**2).max())
                    if t%128==127 or t==831:
                        item=v['cases'][2*((t-512)//128)+1]
                        eq(worst,(item['io'][0]['probe']-item['q'])**2)
                for case in v['cases']:
                    if case['t']!=t:continue
                    j=case['j'];h=j//64;ix=[j+2,j+8]
                    for key,val in dict(x=x[j],current=c[j,:2],target=target[j],q=q[j,0],future=x[ix],bank=y[h],raw=rp[j,0]).items():eq(case[key],val)
                    for key,val in dict(z=a[0][j],fast=p[j],now=now[j],a=a[2][h],slow=a[3][h,0],probe=a[4][j,0],truth=x[ix]@u.net.sender.w).items():eq(case['io'][i][key],val)
                    for a1,a2 in zip(case['io'][i]['latent'],[L[0][j],L[3][j]]):eq(a1,a2)
            sc[4,6]=np.mean(q*q);sc[5,6]=np.mean((q-rp)**2)
            eq(H[d,t],sc)
            if t<768:
                for u,out in pred.items():
                    goal=y[:,picks[nets.index(u)],None] if t>=256 else np.zeros((4,1))
                    u.update(t,x,out[0],target,goal,q)
                if t>=512:raw.update(x[:256],np.sign(q-rp))
        for z in (H[d,768:],H[d,608:640],H[d,736:768]):
            cost.extend(z.mean(0)[[5,0,1,2,3,4]])
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,4])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([671,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

