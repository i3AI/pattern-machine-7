from pathlib import Path
import numpy as np,runpy,sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.lifetime_v1 import Lifetime
base=runpy.run_path(str(here.parent/'296/run.py'))
def data(start):
    seeds=range(start,start+20)
    def get(i,d):
        return np.concatenate([np.roll(base['generate'](s+100000*i)[0],-d,axis=0) for s in seeds])
    visible=np.stack([np.repeat(np.random.default_rng([s,301]).random(4096)>=.125,4) for s in seeds])
    return np.repeat(seeds,3),get(0,0),np.concatenate([get(i+1,d) for i,d in enumerate([0,1,2,0])],axis=1),np.repeat(visible,3,axis=0)

def run():
    seeds,x,z,visible=data(30100)
    net=Lifetime(x,seeds)
    clone=Lifetime(x[:1],seeds[:1])
    score=np.zeros((60,16384,5))
    trace=[{} for _ in seeds]
    hits=np.zeros((60,512,3))
    for t in range(16384):
        seen=visible[:,t];v=z[:,t]
        if t==12288:
            assert np.all(net.count>=256)
            stored=np.stack([((net.stamps>4096*i)&(net.stamps<=4096*(i+1))).sum(-1) for i in range(3)],axis=-1)
            assert (stored.sum(-1)==256).all()
            before=net.count.copy()
        out,f,c,w=net.step(np.where(seen[:,None],v,np.nan),seen)
        if t<1024:
            alt=clone.step(np.where(seen[:1,None],v[:1],12345),seen[:1])[0]
            assert np.allclose(alt,out[:1])
        if 12288<=t<12800:hits[:,t-12288]=(net.matches<=4096).mean(-1)
        score[:,t]=((out-v[:,None])**2).mean(-1)
        if t%4==0:
            for j in np.flatnonzero(~seen):
                p=t//4096
                if p not in trace[j]:
                    trace[j][p]=dict(t=t,input=net.window[j,0,-3:-1].copy(),pred=out[j],local=f[j],memory=c[j],weight=w[j],target=v[j])
    eligible=np.lib.stride_tricks.sliding_window_view(np.pad(visible[:,::4],((0,0),(5,0)),constant_values=True),6,axis=1).all(-1)
    assert np.array_equal(eligible.sum(1),net.count)
    rows=[]
    for j,s in enumerate(seeds):
        if j%3==0:rows.append(dict(seed=s))
        def avg(a,b,vis=False):
            ix=visible[j,a:b]==vis
            assert ix.any()
            return score[j,a:b][ix].mean(0)
        visits=[]
        for a in range(0,16384,4096):
            visits.append({key:avg(a+u,a+b,vis) for u,b,name in [(0,512,'early'),(2048,4096,'late'),(0,4096,'full')] for vis,key in [(False,name),(True,name+'Visible')]})
        early=visits[3]['early']
        benefit=early[1]<=.9*min(early[0],early[3])
        adapt=all(v['late'][1]<=1.05*v['late'][0] for v in visits[1:3])
        general=[all(v[k][m]<=.95*v[k][3] for v,k in zip(visits,['late']*3+['full'])) for m in range(3)]
        assert len(trace[j])==4
        rows[-1][base['worlds'][j%3]]=dict(visits=visits,examples=list(trace[j].values()),stored=stored[j],hits=hits[j,~visible[j,12288:12800]].mean(0),writes=net.count[j],before=before[j],benefit=benefit,adapt=adapt,passes=benefit and adapt,general=general)
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
