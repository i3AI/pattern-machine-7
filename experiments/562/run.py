from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r562.transfer import record,apply
from pm7.integrated.r556.bridge import pair,small
from pm7.integrated.r548.state import keys
old=importlib.import_module('experiments.560.run')
def inputs(k,d,j,ref):
    Y,test,m,ports,roles=old.old.world(k,d)
    p=ref['decisions'][2*j][0];ids=np.arange(1024)
    a=ids[m[1-j]&(ids%64>0)];b=ids[m[j]&(ids%64>0)&(ids%64<63)]
    z=small(pair(ports[p]))
    return [(small(pair(Y[1-j]))[a],z[a]),(z[b],Y[j,b+1])],test[1-j],test[j,65:321]
def run(k,d,ref,act,mentor):
    assert mentor['seed']==(k+1)%12 and mentor['d']==12-d
    beta=np.array(mentor['coeff'][-1]);constant=np.mean(np.array(mentor['weights'])[8:,:,:,0])
    costs=[];values=[];samples=[];acts=[];feat=[];weights=[]
    for j in range(2):
        data,x,target=inputs(k,d,j,ref)
        (T,R),f,w=apply([record(*a) for a in data],beta,constant)
        feat.append(f);weights.append(w)
        z=small(pair(x))[64:320]@T
        P=np.concatenate([z@R,np.zeros((1,256,16))]).transpose(1,0,2)
        err=((P-target[:,None])**2).mean(2)
        E,g=old.tasks(k,d,j);H=np.array(act['practice'][j]['model'])
        state=prev=np.zeros((8,16))
        decisions=[];hits=[];forecasts=[]
        for t,q in enumerate(g):
            a=((((P[t]+.8*prev)[:,None]+keys@H)@q-.04)**2).argmin(1)
            decisions.append(a)
            prev=.8*prev+keys[a]@H;state=.8*state+keys[a]@E
            hits.append((state+target[t])@q);forecasts.append((prev+P[t])@q)
        loss=(np.array(hits)-.04)**2
        np.testing.assert_array_equal(np.array(decisions)[:,2],np.array(act['acts'][j])[:,0])
        np.testing.assert_allclose(np.array(hits)[:,2],np.array(act['hits'][j])[:,0],atol=1e-10)
        np.testing.assert_allclose(err[:,2],np.array(ref['values'][2*j])[:,0],atol=1e-10)
        acts.append(decisions);values.extend([err,loss]);costs.extend([err.mean(0),loss.mean(0)])
        for t in (0,128,int((loss[:,0]-loss[:,2]).argmax())):
            samples.append(dict(t=t,x=x[63+t:65+t],msg=z[:,t],out=P[t],target=target[t],q=g[t],pred=forecasts[t],hits=hits[t],buttons=H,true=E))
    return dict(seed=k,d=d,beta=beta,constant=constant,cost=costs,values=values,samples=samples,acts=acts,features=feat,weights=weights,win=[costs[i][0]<costs[i][2] for i in (1,3)])
def estimate(rows):
    draws=np.random.default_rng([562,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (3,9) for i in range(4)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c])
if __name__=='__main__':
    A,B,C=[json.loads((here.parent/n/'results.json').read_text()) for n in ('558','559','561')]
    rows=[run(r['seed'],r['d'],r,s,C[(1-i//12)*12+(i+1)%12]) for i,(r,s) in enumerate(zip(A,B))]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

