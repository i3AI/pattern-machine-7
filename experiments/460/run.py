from pathlib import Path
import json,sys
from importlib import import_module
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r456.relations import *
from pm7.integrated.r457.questions import *
from pm7.integrated.r458.effects import *
from pm7.integrated.r459.dynamics import *
from pm7.integrated.r460.selection import *
prior=import_module('experiments.459.run')
names=['Independent','Split','Random','Original']
def setup(seed):
    e,b,t,a,d,data=prior.samples(seed)
    (u,ak,y,_),(v,bk,x,_)=[h[1] for h in data]
    wa=train(u,ak);wb=train(v,bk)
    pa=project(u[:-1],wa,'Effect');pb=project(v[:-1],wb,'Effect')
    A=projected_bank(u,wa,pa)
    dest=roll(x,wb,4)
    goal=projected_bank(y,wa,pa);cand=projected_bank(dest.reshape(-1,48),wb,pb).reshape(24,121,13,12)
    start,acts,photos,targets=prior.trials(seed+100,e,b[1],data[1][3])
    enc=lambda z:projected_bank(z,wb,pb)
    initial=enc(start);gallery=enc(photos);lower=start;test=[]
    for n,k in enumerate(acts.T,1):
        lower=step(lower,wb,k)
        if n in (1,4):
            rooms,pic=targets[len(test)]
            test.append((rooms,pic,enc(pic),lower,enc(lower)))
    return locals()
def evaluate(s,name):
    q=select(s['A'][:-1],name,s['seed'])
    code=lambda z:read(z,q).astype(float)
    g=code(s['goal']);c=code(s['cand']);a=s['a'];d=s['d']
    ix=(c[a]!=g[d,None]).sum(2).argmin(1);end=s['t'][a,ix]
    routes=[]
    for i in sorted(set([0,*np.where(end!=d)[0][:1]])):
        room=end[i];phase=(s['data'][1][2][0,a[i]]+len(paths[ix[i]]))%3
        routes.append(dict(i=i,x=s['x'][a[i]],y=s['y'][d[i]],forecast=s['dest'][a[i],ix[i]],
            truth=s['b'][1,room]+s['data'][1][3][phase],output=c[a[i],ix[i]],target=g[d[i]]))
    w=fit(code(s['A']),s['ak']);gallery=code(s['gallery']);z=code(s['initial']);out=[]
    for n,k in enumerate(s['acts'].T,1):
        z=step(bias(z),w,k)
        if n in (1,4):
            rooms,pic,target,raw,low=s['test'][len(out)]
            pred=closest(z,gallery);local=closest(code(low),gallery)
            err=((z-code(target))**2).mean(1)
            ex=[]
            for i in sorted(set([0,*np.where(pred!=rooms)[0][:1]])):
                ex.append(dict(i=i,x=s['start'][i],actions=s['acts'][i,:n],code=code(s['initial'][i]),output=z[i],
                               target=code(target[i]),raw=raw[i],lower=code(low[i]),actual=pic[i]))
            out.append(dict(rooms=rooms,pred=pred,local=local,err=err,examples=ex))
    scores=[(end==d).mean()]+[(h[j]==h['rooms']).mean() for j in ['pred','local'] for h in out]
    return dict(q=q,ix=ix,end=end,routes=routes,out=out,scores=scores,rank=np.linalg.matrix_rank(bias(gallery)),gallery=gallery)
def run(seed):
    s=setup(seed)
    methods=[evaluate(s,name) for name in names]
    h,l,r,o=[v['scores'] for v in methods]
    checks=[h[0]>=.8,h[0]>=o[0]-.1,min(h[1:3])>=.75,h[1]>=h[3]-.1,h[2]>=h[4]-.1,h[2]>=o[2]+.15]
    return dict(seed=seed,start=s['a'],goal=s['d'],methods=methods,checks=checks,passes=all(checks),choice=h[2]>=max(l[2],r[2])+.10)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(seed) for seed in range(46000,46020)],default=lambda x:x.tolist(),allow_nan=False))
