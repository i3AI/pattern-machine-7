from pathlib import Path
import json,sys
from importlib import import_module
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r456.relations import *
from pm7.integrated.r457.questions import *
from pm7.integrated.r458.effects import *
world=import_module('experiments.456.run').world
names=['Effect','Raw','Variance','Mean','Clean','Clean Effect']
def samples(seed):
    rng,e,b,walks=world(seed)
    s=np.arange(24);t=graph_paths(s,e)
    a,d=np.where((t[:,13:,None]==s).any(1)&~(t[:,:13,None]==s).any(1))
    data=[]
    for j,(x,k) in enumerate(walks):
        overlay=1.5*rng.choice([-1.,1.],(2+j,48))
        h=b[j]+.2*rng.normal(size=(24,48));phase=rng.integers(j+2,size=(2,24))
        data.append(((x,k,h,h),(x+overlay[np.arange(len(x))%(j+2)],k,h+overlay[phase[0]],h+overlay[phase[1]]),phase,overlay))
    return e,b,t,a,d,data

def run(seed):
    e,b,t,a,d,data=samples(seed)
    results=[]
    for j,name in enumerate(names):
        clean=j>=4;mode=['Effect','Raw','Variance','Mean','Raw','Effect'][j]
        inputs=[v[int(not clean)] for v in data]
        w=[train(x,k) for x,k,h,h2 in inputs]
        p=[project(z[0][:-1],m,mode) for z,m in zip(inputs,w)]
        q=questions(projected_bank(inputs[0][0][:-1],w[0],p[0]),'Greedy',seed)
        codes=[read(projected_bank(np.vstack(z[2:]),m,u),q).reshape(2,24,-1) for z,m,u in zip(inputs,w,p)]
        flips=np.mean([np.mean(z[0]!=z[1]) for z in codes])
        dest=roll(inputs[1][2],w[1],4)
        cand=read(projected_bank(dest.reshape(-1,48),w[1],p[1]),q).reshape(24,121,24)
        ix=(cand[a]!=codes[0][0,d,None]).sum(2).argmin(1)
        end=t[a,ix]
        results.append(dict(q=q,codes=codes,flips=flips,ix=ix,end=end,score=(end==d).mean(),chosen=cand[a,ix],forecast=dest,p=p))
    scores=[z['score'] for z in results]
    h,r,v,m,c,f=scores
    checks=[h>=.8,h>=c-.1,h>=r+.2,h>=v+.2,h>=m+.2,results[0]['flips']<=.05,f>=c-.1]
    ex=[]
    for i in sorted(set([0,len(d)//2,len(d)-1,*np.where(results[0]['end']!=d)[0][:1]])):
        row=[]
        for j,z in enumerate(results):
            w=data[1];k=int(j<4);idx=z['ix'][i];room=z['end'][i]
            truth=b[1,room]+(w[3][(w[2][0,a[i]]+len(paths[idx]))%3] if k else 0)
            row.append(dict(x=w[k][2][a[i]],y=data[0][k][2][d[i]],forecast=z['forecast'][a[i],idx],truth=truth))
        ex.append(dict(i=i,rows=row))
    for z in results:del z['forecast']
    return dict(seed=seed,edges=e,start=a,goal=d,methods=results,score=scores,examples=ex,
                phases=[v[2] for v in data],passes=all(checks),checks=checks,viable=c>=.8)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(seed) for seed in range(45800,45820)],default=lambda x:x.tolist(),allow_nan=False))
