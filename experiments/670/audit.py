import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.670.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    for d,w in enumerate([24,96]):
        X,C=m.world(k,w);net=m.System(k,w);from pm7.integrated.r667.system import Network
        ref=Network(k+300,w,0);cases=r['data'][d]
        assert set(np.unique(abs(C[512:768])))=={.5,1.5}
        for t,(x,c) in enumerate(zip(X,C)):
            b=t//128%2;idx=np.arange(4)[:,None]*64+np.arange(32,64)
            target=c[np.arange(256)[:,None]+[2,8]*2,[0,0,2,2]]
            q=c[4:260,5:6];y=(c[idx,4]**2+c[idx,5]**2).mean(1)[:,None]/2
            if t==512:fixed=[l.w.copy() for l in net.maps[0]]
            vals,now,f,L=net.predict(x,t)
            if t>=512:
                if t%128==0:worst=0
                worst=max(worst,((f[:,0,2:]-target[:,2:])**2).mean(1).max())
                if t%128==127:
                    item=cases[2*((t-512)//128)+1];eq(worst,np.mean((np.array(item['p'][0][2:])-item['target'][2:])**2))
            a=x@net.net.sender.w
            rv=ref.predict(x[:256])
            for actual,expected in zip(vals,rv):assert np.array_equal(actual,expected)
            ref.adapt(x[:256],rv,t,target,y,q)
            if k==0:
                rold=[row[b].w.copy() for row in net.readers]
                old=[[l.w.copy() for l in row] for row in net.maps]
                for i,(Z,M,R) in enumerate([(a,old[0],net.readers[0]),(a,fixed if t>=512 else old[0],net.readers[0]),(a,old[0],net.readers[1]),(x,old[1],net.readers[2])]):
                    j=[0,2,3,4][i];W=np.eye(4) if R is None else np.column_stack([l.w for l in R])
                    eq(now[:,j],Z[:256]@W)
                    for h in (0,1):
                        eq(L[i][:,h],Z[:256]@M[h]);eq(f[:,j,h::2],Z[:256]@(M[h]@W))
            for s in cases:
                if s['t']!=t:continue
                j=s['j'];ix=[j+2,j+8]
                for key,v in dict(x=x[j],c=c[j,:4],p=f[j],now=now[j],target=target[j],future=x[ix],truth=a[ix],coord=c[ix,:4]).items():eq(s[key],v)
                for l,v in zip(s['latent'],L):eq(l,v[j])
                for l,v in zip(s['io'],[vals]):
                    for key,g in dict(z=v[0][j],a=v[2][j//64],p=v[3][j//64,0],q=q[j,0],y=y[j//64,0],h=v[4][j,0]).items():eq(l[key],g)
            scores=np.zeros((6,6))
            for i in (0,1):
                sl=slice(2*i,2*i+2)
                scores[i]=np.mean((target[:,None,sl]-f[:,:,sl])**2,(0,2))
                scores[i+2]=np.mean((c[:256,None,2*i]-now[:,:,i])**2,0)
            if t>=256:scores[4,0]=np.mean((vals[3]-y)**2)
            if t>=512:scores[5,0]=np.mean((vals[4]-q)**2)
            eq(scores,H[d,t])
            off=[row[1-b] for row in net.readers]+[net.net.fast[1-b]];weights=[l.w.copy() for l in off]
            net.update(t,x,vals,target,y,q)
            for l,g in zip(off,weights):assert np.array_equal(l.w,g)
            if k==0:
                for Z,row,g in zip([a[2:258],a[:256],x[2:258]],net.readers,rold):
                    l=row[b];eq((l.M+.1*np.eye(len(g)))@(l.w-g),.16*Z.T@np.sign(c[2:258,2*b,None]-Z@g)/256)
                for Z,row,prev in zip([a,x],net.maps,old):
                    for h,l,g in zip((2,8),row,prev):eq((l.M+.1*np.eye(len(g)))@(l.w-g),.16*Z[:256].T@np.sign(Z[h:h+256]-Z[:256]@g)/256)
        V=H[d,512:].reshape(4,128,6,6);cost.extend([V[::2,-32:,1].mean((0,1)),*V[:,:,4:].mean((0,1)),*V[:,-32:,:4].mean(1).reshape(16,6)])
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,1])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([670,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

