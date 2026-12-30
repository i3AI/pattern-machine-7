from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r557.link import train,stream
stable=importlib.import_module('experiments.556.run')
changing=importlib.import_module('experiments.555.run')
from pm7.integrated.r556.bridge import small,pair
def fixed(k,d):
    Y,test,m=stable.world(k,d)
    ids=np.arange(1024);times=stable.times
    z=small(pair(Y[2]))
    for j in (0,1):
        u=1-j
        X=small(pair(Y[u]));x=small(pair(test[u]))[times]
        a=m[u]&(ids%64>0)
        T,wt=train(X[a],z[a])
        msg=x@T
        for h in (1,3):
            b=m[j]&(ids%64>0)&(ids%64<64-h)
            assert not (a&b).any()
            y=Y[j,ids[b]+h]
            R,wr=train(z[b],y)
            D,wd=train(X[b],y)
            out=np.concatenate([msg@R,np.zeros((1,len(x),16)),np.roll(msg.reshape(4,len(x),2,4),2,3).reshape(msg.shape)@R,x@D])
            target=test[j,times+h]
            v=((out-target)**2).mean(2).T
            examples=[]
            for i in [0,int((v[:,0]-v[:,1]).argmax())]:
                t=times[i]
                examples.append(dict(t=t,x=test[u,t-1:t+1],msg=msg[:,i],actual=small(pair(test[2]))[t],out=out[:,i],target=target[i]))
            yield v,examples,[wt,wr,wd]
def switched(k,d):
    y,c,starts=changing.prev.world(k,d)
    values=[[] for _ in range(10)];samples={};worst={}
    for flip in (0,1):
        m=changing.schedule(k,y,starts,flip)
        for j in (0,1):
            for t,x,p,w in stream(np.where(m[:,:,None],y,np.nan),m,j):
                if t+1<starts[3]:continue
                l=np.searchsorted(starts,t+1,'right')-1
                new=changing.prev.order[l] not in changing.prev.order[:l]
                off=t+1-starts[l]
                i=(2*new+int(off>=56)) if not m[t+1,j] else 4
                out=np.vstack([p,np.zeros(16)])
                v=((out-y[t+1,j])**2).mean(1)
                values[2*i+j].append([flip,t,w,*v])
                if i==4:continue
                if (i,j) not in samples or v[0]-v[1]>worst[i,j]:
                    samples[i,j]=dict(t=t,flip=flip,w=w,x=y[t-1:t+1,1-j],out=out,target=y[t+1,j])
                    worst[i,j]=v[0]-v[1]
    return [np.array(a) for a in values],[samples[i,j] for i in range(4) for j in (0,1)]
def run(k,d,s,c):
    values,samples,wt=zip(*fixed(k,d))
    for i,v in enumerate(values):
        np.testing.assert_allclose(v[:,[1,4,6,10]],np.array(s['values'][i])[:,[1,7,3,6]],atol=1e-11)
    v,ex=switched(k,d)
    for a,b in zip(v,c['values']):
        np.testing.assert_allclose(a[:,[0,1,4,7]],np.array(b)[:,[0,1,4,7]],atol=1e-11)
    groups=list(v)+[np.vstack(v[j:8:2]) for j in (0,1)]
    cost=[a.mean(0) for a in values]+[a[:,3:].mean(0) for a in groups]
    return dict(seed=k,d=d,cost=cost,stable=values,samples=samples,wt=wt,changing=v,ex=ex,weights=[a[:,2].mean() for a in groups],win=[a[0]<a[4] for a in cost[:4]])
def estimate(rows):
    draws=np.random.default_rng([557,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (3,9) for i in range(16)]
    def fx(j):return [[stat(a-x[:,j]) for a in x.T] for x in c]
    return dict(cost=[x.mean(0) for x in c],effects=fx(0),other=[fx(j) for j in range(1,4)],
        direct=[[stat(x[:,4]-x[:,j]) for j in range(9,13)] for x in c if x.shape[1]==13])
if __name__=='__main__':
    a,b=[json.loads((here.parent/n/'results.json').read_text()) for n in ('556','555')]
    rows=[run(r['seed'],r['d'],r,s) for r,s in zip(a,b)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

