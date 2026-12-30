from pathlib import Path
import numpy as np,runpy,sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.slow_context_302 import Context,Unit
prev=runpy.run_path(str(here.parent/'301/run.py'))
def run():
    seeds,x,z,visible=prev['data'](30200)
    net=Context(60)
    alt=Context(1)
    check=Unit(1,8)
    for y in x.transpose(1,0,2):
        net.step(y,np.ones(60,bool))
        alt.step(y[:1],np.ones(1,bool))
        check.step(y[:1],y[:1],np.ones(1,bool))
    score=np.zeros((60,16384,6))
    trace=[{} for _ in seeds]
    for t in range(16384):
        seen=visible[:,t];v=z[:,t]
        ctx=net.ctx
        out=net.step(np.where(seen[:,None],v,np.nan),seen)
        if t<1024:
            other=alt.step(np.where(seen[:1,None],v[:1],12345),seen[:1])
            assert np.allclose(out[:1],other) and np.allclose(out[:1,4],check.forecast)
            check.step(v[:1] if seen[0] else check.forecast,v[:1],seen[:1])
        score[:,t]=((out-v[:,None])**2).mean(-1)
        if t%4==0:
            for j in np.flatnonzero(~seen):
                p=t//4096
                if p not in trace[j] and (t==0 or visible[j,t-1]):
                    prior=z[j,t-2:t] if t else x[j,-2:]
                    trace[j][p]=dict(t=t,input=prior,context=ctx[j],pred=out[j],target=v[j])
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
        vis=avg(0,16384,True)
        def passes(m,b):
            tests=[(visits[i]['late' if i<3 else 'early'],1.05 if i==0 else .95) for i in range(4)]+[(vis,1.05)]
            return all(a[m]<=factor*a[b] for a,factor in tests)
        assert len(trace[j])==4
        rows[-1][prev['base']['worlds'][j%3]]=dict(visits=visits,examples=list(trace[j].values()),visible=vis,passes={k:passes(m,4) for m,k in enumerate(net.methods[:4])},loopAgainst={k:passes(0,m) for m,k in enumerate(net.methods[1:4],1)})
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
