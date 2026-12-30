import numpy as np,sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.compress_v2 import Compress
from pm7.spatial_v1 import neighbors,history,ridge
truth=.98*np.array([[1,0,0],[0,0,1],[0,1,0],[0,-1,0],[-1,0,0],[0,0,-1]])
def field(seed):
    rng=np.random.default_rng(seed)
    groups=[[0,1,2],[3,4,5],[0,1,2],list(range(6))]
    seq=np.stack([np.roll(np.repeat(rng.permutation(g),48//len(g)),rng.integers(48)) for g in groups for _ in range(80)])
    lengths=rng.integers(20,53,len(seq))
    ev=np.repeat(np.arange(len(seq)),lengths)
    age=np.arange(len(ev))-np.repeat(np.cumsum(lengths)-lengths,lengths)
    z=np.empty((len(ev)+1,48));z[0]=rng.normal(0,.5,48)
    noise=rng.normal(0,.5*np.sqrt(1-.98**2),ev.shape+(48,))
    l=seq[ev]
    for t,r in enumerate(l):
        z[t+1]=(neighbors(z[t])*truth[r]).sum(1)+noise[t]
    return z,l,ev,age

def run(s):
    z,l,ev,age=field(s)
    x=neighbors(z[:-1]);y=z[1:];h=history(x);v=history(y[:,:,None])
    nets=[Compress(k) for k in ('merge','least','frozen')]+[Compress('open',len(x)//12+1)]
    pred=np.empty((len(y),5,48))
    row=dict(seed=s,states=[],windows={},examples=[],log=[[],[]])
    gram=np.tile(.05*np.eye(3),(6,1,1));cross=np.zeros((6,3,1))
    audit=[[] for _ in range(8)]
    ends=np.searchsorted(ev,[80,160,240])
    def snapshot():
        weights=[m.bank.maps()[:,:,0] for m in nets]
        row['states'].append(dict(weights=weights,dist=[np.linalg.norm(w[:,None]-truth[None],axis=2).min(0) for w in weights]))
    for a in range(0,len(y),12):
        if ((ends>=a)&(ends<a+12)).any():snapshot()
        b=min(a+12,len(y));sl=slice(a,b)
        for i,m in enumerate(nets):
            pred[sl,i]=m.predict(x[sl],h[sl],v[sl])
        pred[sl,4]=(x[sl]*np.linalg.solve(gram,cross)[:,:,0][l[sl]]).sum(2)
        if b-a<12:continue
        for i,m in enumerate(nets):
            check=i==0 and len(row['log'][0])<2
            if check:
                n=m.bank.size
                if n:
                    costs=((x[sl]@m.bank.maps()[:,:,0].T-y[sl,:,None])**2).mean(0)
                    for j in np.flatnonzero(costs.min(1)<=.02):
                        audit[costs[j].argmin()].append((x[sl,j],y[sl,j]))
            r=m.block(x[sl],y[sl])
            if r is not None:
                r['tick']=b
                row['log'][i].append(r)
            if check:
                if r is not None:
                    u,j=r['keep'],r['free']
                    loss=0
                    for index,w in zip((u,j),r['old']):
                        X=np.concatenate([q[0] for q in audit[index]])
                        loss+=np.sum((X@(r['joint']-w))**2)
                    assert np.isclose(loss,r['loss'])
                    audit[u].extend(audit[j])
                    audit[j]=[(x[sl,r['site']],y[sl,r['site']])]
                elif n<m.bank.size:
                    w=m.bank.maps()[-1,:,0]
                    guesses=ridge(x[sl].transpose(1,0,2),y[sl].T[:,:,None])[:,:,0]
                    j=np.linalg.norm(guesses-w,axis=1).argmin()
                    assert np.allclose(guesses[j],w)
                    audit[n].append((x[sl,j],y[sl,j]))
                for index in range(m.bank.size):
                    assert m.counts[index]==12*len(audit[index])
        for k in range(6):
            mask=l[sl]==k;X=x[sl][mask];Y=y[sl][mask]
            gram[k]+=X.T@X;cross[k]+=X.T@Y[:,None]
    snapshot()
    assert all(n.bank.size<=8 for n in nets[:3])
    assert (nets[-1].bank.size>8)==bool(row['log'][0])==bool(row['log'][1])
    loss=((pred-y[:,None])**2).mean(2)
    for key,start,end in [('first',50,80),('onset',80,90),('new',130,160),('return',160,170),('mixed',290,320)]:
        mask=(ev>=start)&(ev<end)
        row['windows'][key]={k:loss[mask&m].mean(0) for k,m in [('late',age>=4),('early',age<4),('full',age>=0)]}
        j=np.flatnonzero(mask&(age==5))[0]
        row['examples'].append(dict(tick=j+1,x=z[j],target=y[j],pred=pred[j],rule=l[j]))
    a=np.array([row['windows'][k]['late'] for k in ('first','new','return','mixed')])
    row['quality']=all(a[:,0]<=np.minimum(1.5*a[:,4]+.002,1.2*a[:,3]+.002))
    row['discovery']=[all(max(row['states'][j]['dist'][i])<=.2 for j in (1,3)) for i in range(4)]
    row['passes']=row['quality'] and row['discovery'][0]
    row['advantage']=a[2:,0].mean()<=.8*a[2:,1].mean()
    return row
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(31900,31920)],default=lambda x:x.tolist(),allow_nan=False))
