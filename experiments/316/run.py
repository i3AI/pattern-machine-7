from pathlib import Path
import numpy as np,sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.online_spatial_v1 import OnlineSpatial,ridge,neighbors,history
truth=.98*np.array([[1,0,0],[0,0,1],[0,1,0],[0,-1,0]])
def field(rng,n):
    groups=([[0,1]]*60+[[2,3]]*60+[[0,1]]*20+[list(range(4))]*60) if n==24 else [list(range(4))]*40
    seq=np.stack([np.roll(np.repeat(rng.permutation(g),n//len(g)),rng.integers(n)) for g in groups])
    lengths=rng.integers(20,53,len(seq))
    ev=np.repeat(np.arange(len(seq)),lengths)
    age=np.arange(len(ev))-np.repeat(np.cumsum(lengths)-lengths,lengths)
    z=np.empty((len(ev)+1,n));z[0]=rng.normal(0,.5,n)
    noise=rng.normal(0,.5*np.sqrt(1-.98**2),ev.shape+(n,))
    labels=seq[ev]
    for t,r in enumerate(labels):
        z[t+1]=.98*np.choose(r,[np.roll(z[t],1),np.roll(z[t],-1),z[t],-z[t]])+noise[t]
    assert np.allclose((neighbors(z[:-1])*truth[labels]).sum(2)+noise,z[1:])
    return z,ev,age,labels

def run(s):
    rng=np.random.default_rng(s)
    net=OnlineSpatial()
    gram=np.tile(.05*np.eye(3),(5,1,1));cross=np.zeros((5,3,1))
    row=dict(seed=s,windows={},examples=[],states=[])
    for n in (24,72):
        z,ev,age,l=field(rng,n)
        x=neighbors(z[:-1]);y=z[1:]
        h=history(x);v=history(y[:,:,None])
        private=(x[:,:,None]@ridge(h,v))[:,:,0,0]
        pred=np.empty((len(y),5,n))
        if n==72:assert np.array_equal(net.bank.maps()[:,:,0],row['states'][-1]['weights'])
        boundaries={i:np.searchsorted(ev,i) for i in (60,120,140)}
        def snapshot(t):
            weights=net.bank.maps()[:,:,0]
            dist=np.linalg.norm(weights[:,None]-truth[None],axis=2).min(0)
            row['states'].append(dict(t=t,weights=weights,dist=dist,skipped=net.skipped,total=net.total))
        for a in range(0,len(y),12):
            if n==24:
                for stop in (60,120,140):
                    if a<=boundaries[stop]<a+12:snapshot(boundaries[stop])
            b=min(a+12,len(y));sl=slice(a,b)
            w=np.linalg.solve(gram,cross)[:,:,0]
            pred[sl,0]=net.predict(x[sl],h[sl],v[sl])
            pred[sl,1]=(x[sl]*w[l[sl]]).sum(2)
            pred[sl,2]=x[sl]@w[4]
            pred[sl,3]=private[sl]
            pred[sl,4]=z[sl]
            if a==0:pred[0,[0,2,3]]=z[0]
            if a in (24,120):
                assert np.array_equal(h[a],x[a-4:a].transpose(1,0,2))
                assert np.array_equal(v[a,:,:,0],y[a-4:a].T)
                if n==24:assert np.allclose(w[4],ridge(x[:a].reshape(-1,3),y[:a].reshape(-1,1))[:,0])
            if b-a==12:
                net.update(x[sl],y[sl])
                for k in range(5):
                    mask=(l[sl]==k) if k<4 else np.ones_like(l[sl],bool)
                    X=x[sl][mask];Y=y[sl][mask]
                    gram[k]+=X.T@X
                    cross[k]+=X.T@Y[:,None]
        loss=((pred-y[:,None])**2).mean(2)
        windows=[('motion',30,60),('sign',90,120),('return',120,130),('mixed',170,200)] if n==24 else [('expand',0,5)]
        for name,u,b in windows:
            mask=(ev>=u)&(ev<b)
            row['windows'][name]={k:loss[mask&m].mean(0) for k,m in [('late',age>=4),('early',age<4),('full',age>=0)]}
            i=np.flatnonzero(mask&(age==5))[0]
            row['examples'].append(dict(tick=i+1,x=z[i],target=y[i],pred=pred[i],rule=l[i]))
        snapshot(len(y))
    row['discovery']=all(row['states'][i]['dist'].max()<=.2 for i in (1,4))
    row['passes']=all(w['late'][0]<=min(1.5*w['late'][1]+.002,.75*w['late'][2],.75*w['late'][4],.85*w['late'][3] if k in ('mixed','expand') else np.inf) for k,w in row['windows'].items())
    return row
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(31600,31620)],default=lambda x:x.tolist(),allow_nan=False))
