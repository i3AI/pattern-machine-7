from pathlib import Path
import sys,json,runpy,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.delays_v1 import Delays
base=runpy.run_path(str(here.parent/'322/run.py'))
worlds=['motion','sound','diffusion']
def mask(seed):
    g=np.random.default_rng([seed,326])
    seen=np.ones(4096,bool)
    for i in range(256,4096,8):
        if g.random()<.25:
            a=i+g.integers(5)
            seen[a:a+4]=False
    return seen
def process(data,seen,orders,check=False):
    n,T,c=data.shape
    multi=Delays(4*n)
    pool=Delays(n,True)
    last=np.zeros((n,8))
    out=[];states=[];trace=[]
    for t in range(T):
        visit,i=divmod(t,1024)
        w=(orders+[0,1,2,0][visit])%3
        change=(i==0)|((w!=2)&((i+[13,27,41,55][visit])%np.where(w==0,64,128)==0))
        bound=np.r_[np.zeros(n*3,bool),change]
        visible=seen[:,t,None]
        x=np.where(visible,data[:,t],0)
        last=np.where(visible,x,last)
        a,z=multi.step(np.tile(x,(4,1)),np.tile(visible,(4,1)),bound)
        b,v=pool.step(x,visible)
        out.append(np.concatenate([a.reshape(4,n,2,8),b[None],np.stack((last,last),1)[None]],0))
        states.append(np.concatenate([z.reshape(4,n,8),v[None],last[None]],0))
        if check:
            trace.append([u.queue[-1][0][0] for u in multi.units])
    if check:
        for j,u in enumerate(multi.units):
            ix=seen[0,u.h:]
            A=np.array(trace)[:-u.h,j][ix]
            Y=data[0,u.h:][ix]
            assert np.allclose(u.model.weights[0],np.linalg.solve(np.eye(17)+A.T@A,A.T@Y))
    return np.stack(out,2).swapaxes(0,1),np.stack(states,2).swapaxes(0,1)

def summarize(data,seen,p,z):
    loss=np.stack([((p[:,:-8,j]-data[None,h:h+4088])**2).mean(2) for j,h in enumerate([1,8])],-1)
    windows=[];examples=[]
    def record(t):
        return dict(t=int(t),previous=z[:,t-1],input=z[:,t],current=data[t],pred=p[:,t],actual=data[[t+1,t+8]],error=loss[:,t])
    for j in range(4):
        ix=j*1024+(np.arange(256,1016) if j<3 else np.arange(248))
        gap=ix[~seen[ix]]
        assert len(gap)
        windows.append([loss[:,group].mean(1) for group in [gap,ix[seen[ix]]]])
        for t in [gap[0],gap[loss[0,gap,1].argmax()],gap[(loss[1,gap,0]-loss[0,gap,0]).argmax()]]:
            examples.append(record(t))
    windows=np.array(windows)
    g,v=windows.mean(0)
    def passed(i):
        return bool((g[i]<=.9*np.minimum(g[1],g[5])).all() and (g[i]<=1.05*g[4]+.0005).all() and (v[i]<=1.05*v[1]+.0005).all() and (windows[3,0,i]<=1.1*windows[3,0,1]+.001).all())
    return dict(windows=windows,examples=examples,blend=passed(0),timing=passed(3),weight=bool((g[0]<=.95*g[2]).all()))
def run():
    seeds=range(32600,32620)
    data=np.concatenate([base['data'](s) for s in seeds])
    seen=np.repeat(np.stack([mask(s) for s in seeds]),3,0)
    orders=np.arange(len(data))%3
    idx=np.s_[:3,:400]
    a=process(data[idx],seen[idx],orders[:3],True)
    b=process(np.where(seen[idx][:,:,None],data[idx],np.nan),seen[idx],orders[:3])
    assert all(np.array_equal(i,j) for i,j in zip(a,b))
    rows=[dict(seed=s) for s in seeds]
    for start in range(0,len(data),15):
        sl=slice(start,start+15)
        p,z=process(data[sl],seen[sl],orders[sl])
        for j in range(len(p)):
            i=start+j
            rows[i//3][worlds[i%3]]=summarize(data[i],seen[i],p[j],z[j])
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
