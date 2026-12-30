import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.680.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    for d,late in enumerate((True,False)):
        x,X,A,obs,T=m.world(k,late);row=r['data'][d]
        rng=np.random.default_rng([680,k]);s=rng.normal(size=x.shape);M=np.linalg.qr(rng.normal(size=(8,8,8)))[0]
        eq(A,rng.choice([-1,1],A.shape))
        noise=.3*rng.normal(size=A.shape)
        offsets=np.arange(9,21) if late else np.arange(4)
        sel=np.arange(256,len(x),19)
        eq(X[sel],x[sel[:,None]-offsets].sum(1)/np.sqrt(len(offsets)))
        eq(T[sel,:,0],s[sel[:,None]-offsets,: ,0].sum(1)/np.sqrt(len(offsets)))
        eq(T[:,:,1],np.roll(T[:,:,0],-1,1))
        eq(obs[8:],noise[8:]+A[6:-2]*T[6:-2,:,0]+A[:-8]*T[:-8,:,1])
        net=m.Net(k);net.issue(x[:256],X[:256]);rgen=np.random.default_rng([680,k,2])
        G=np.random.default_rng([680,k,3]).normal(size=(64,16));G/=np.sqrt((G**2).sum(1))[:,None]
        base=[];worst=0
        for t in range(320):
            j=256+136*t;sl=slice(j,j+136);ix=np.arange(j,j+128)
            V=net.issue(x[sl],X[sl]);h,der,z,u,v,out,p=[q[:128] for q in V]
            eq(row['rates'][t],np.vstack([net.a,net.b]))
            truth=T[ix];target=A[ix,:,None]*np.stack([obs[ix+2],obs[ix+8]],2)
            if k==0 and t%16==0:
                eq(out[:,0,:,0],.3*u[:,0]);eq(out[:,2,:,2],z[:,6]);eq(p,(out[:,:,:,:,None]*net.W).sum(3))
            score=truth.reshape(128,16)@G.T
            act=np.where(p.reshape(128,6,16)@G.T<0,-1,1)
            loss=2*abs(score[:,None])*(act!=np.sign(score[:,None]))
            eq(H[d,t,0],loss.mean((0,2)));eq(H[d,t,1],np.mean((p-truth[:,None])**2,(0,2,3)))
            if t<256:
                sign=rgen.choice([-1,1],(128,8,2))
                if k==0 and t%16==0:
                    e=target[:,None]-p
                    add=0
                    for l in (0,1):
                        ds=.1*np.roll(sign[:,:,0],-l,1)[:,None,:,None]
                        diff=ds*net.W[:,:,l]
                        add+=np.roll(((e**2-(e-diff)**2).sum(3)/2)/ds[:,:,:,0],l,2)
                    a=net.b.copy();old=net.a[0].copy()
                    rel=(add/np.sqrt(2))[:,[0,3,4]]*.3
                    # Construct the whole impulse response explicitly, independent of backward scan.
                    time=np.arange(128);delta=time[None,:]-time[:,None]
                    gain=np.zeros_like(rel)
                    for l in range(3):
                        for b in range(8):
                            q=a[l,b];M=np.where(delta>=0,(1-q)**np.maximum(0,delta),0)
                            gain[:,l,b]=np.sqrt(q*(2-q))*(M@rel[:,l,b])
                    grad=(der[:,0]*net.S[0]).sum(2)*gain[:,0]
                    odds=old/(1-old)*np.exp(np.clip(.15*grad.mean(0),-.1,.1))
                g=net.learn(V,target,sign)
                if k==0 and t%16==0:
                    eq(g[:,0],gain[:,0]);eq(g[:,3],0);eq(g[:,4],np.roll(gain[:,2],64,0));eq(net.a[0],np.clip(odds/(1+odds),.015,.8))
            else:
                base.append(abs(score).mean());worst=max(worst,loss[:,0].max())
                for item in row['cases']:
                    if item['t']!=t:continue
                    i=item['j'];b=item['g']
                    for name,val in dict(x=x[ix[i]],hist=h[i],z=z[i],goal=G[b].reshape(8,2),target=target[i],truth=truth[i],act=act[i,:,b],loss=loss[i,:,b],msg=out[i],p=p[i]).items():eq(item[name],val)
        eq(worst,row['cases'][1]['loss'][0]);eq(np.mean(base),row['baseline'])
        cost.extend(H[d,256:].mean(0))
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,2])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(2) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([680,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

