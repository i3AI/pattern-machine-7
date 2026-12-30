import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.677.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    data=m.world(k)
    for d,n in enumerate((4,32)):
        x,s,A,noise,a=[v[:,:n] if v.ndim>1 else v[:n] for v in data]
        eq(a,r['data'][d]['rate'])
        X=np.concatenate([x,m.filt(x,.25),m.filt(x,.03125)],2)
        rng=np.random.default_rng([677,k,2]);net=m.Ring(k,n)
        G=np.random.default_rng([677,k,3]).normal(size=(64,32,2))[:,:n]
        G/=np.sqrt(np.sum(G*G,axis=(1,2),keepdims=True))
        prev=np.arange(n)-1;right=(np.arange(n)+1)%n
        worst=0
        for t in range(256):
            j=256+t*136+np.arange(128)
            y=np.stack([noise[j+2]+A[j]*s[j]+A[j-6]*s[j-6][:,right],noise[j+8]+A[j+6]*s[j+6]+A[j]*s[j][:,right]],2)*A[j,:,None]
            tru=np.stack([s[j],s[j][:,right]],2)
            v,p=net.predict(X[j]);eq(v[:,:,:,1],v[:,:,:,0][:,:,right])
            eq(H[d,t,1],np.mean((p-tru)**2,(1,2,3)));eq(H[d,t,2],np.mean((p-y)**2,(1,2,3)))
            if t<192:
                sign=rng.choice([-1,1],(128,32))[:,:n]
                if k==0:
                    eq(v[:,:,:,0],np.sum(X[j][None]*net.S[:,None],3))
                    pert=v+.1*np.stack([sign,sign[:,right]],2)
                    alt=(pert[:,:,:,:,None]*net.R[:,None]).sum(3)
                    gain=np.sum((y-p)**2-(y-alt)**2,3)/2
                    g=(gain+gain[:,:,prev])/np.sqrt(2)
                    g[1]=gain[1].sum(1)[:,None]/np.sqrt(n)
                    g[2]=g[2][:,(np.arange(n)+n//2)%n]
                    v5=gain[5].sum(1)[:,None]
                    g[5]=v5*np.sqrt(np.mean(g[5]**2)/np.mean(v5**2))
                    q=g*sign*10
                    z=((y-p[3])[:,: ,None,:]*net.R[3]).sum(3)
                    q[3]=(z[:,:,0]+z[:,prev,1])/np.sqrt(2);q[4]=0
                    delta=np.mean(q[:,:,:,None]*X[j][None],1)*.04
                    S=net.S+delta/np.maximum(1,np.linalg.norm(delta,axis=2,keepdims=True)/.2)
                    S/=np.linalg.norm(S,axis=2,keepdims=True)
                net.learn(X[j],v,p,y,sign)
                if k==0:eq(net.S,S)
            else:
                truth=np.einsum('tni,gni->tg',tru,G)
                act=np.where(np.einsum('mtni,gni->mtg',p,G)<0,-1,1)
                loss=2*np.abs(truth)*(np.sign(truth)!=act)
                eq(H[d,t,0],loss.mean((1,2)));worst=max(worst,loss[0].max())
                for item in r['data'][d]['cases']:
                    if item['t']!=t:continue
                    i=item['j'];b=item['g']
                    for name,val in dict(x=X[j[i]],goal=G[b],target=y[i],truth=tru[i],act=act[:,i,b],loss=loss[:,i,b],v=v[:,i],p=p[:,i]).items():eq(item[name],val)
        eq(worst,r['data'][d]['cases'][1]['loss'][0]);eq(net.S[0],r['data'][d]['sender'])
        cost.extend(H[d,192:].mean(0))
    cost.append(cost[3]-cost[0]);eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,1])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(2) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([677,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

