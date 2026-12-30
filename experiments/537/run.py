from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r537.cancel import cancellation,stream,probe
parent=importlib.import_module('experiments.536.run')
def run(k):
    y,c,E,b,a,_=parent.world(k)
    expected,snaps=cancellation(y,b,a)
    exact=y.copy()
    for i in (0,1):exact[1+2*i::4]-=a[:,None,None]*E[i,b]
    fields=[(y-expected).clip(0,1),y,(y+expected).clip(0,1),exact,c,(y-expected).clip(0,1)]
    models=[stream(x,k,j==5) for j,x in enumerate(fields)]
    test=parent.base((k+1)%12)
    samples=[];values=[];held=[]
    for j in range(2,6):
        t=192*j;ids=t+np.arange(192).reshape(8,24)[:,1:23:2].ravel()
        raw=np.stack([m[0][ids] for m in models],1)
        loss=((raw-c[ids+1,None])**2).mean((2,3))
        values.append(loss)
        u=192*(j^1);movie=test[u:u+192];idx=np.arange(192).reshape(8,24)[:,1:-1].ravel()
        pp=np.stack([probe(movie,m[1][j]) for m in models],1)
        err=((pp-movie[idx+1,None])**2).mean((2,3));held.append(err)
        l=int(np.argmax(loss[:,0]-loss[:,1]));i=ids[l];z=idx[0]
        samples.append(dict(t=int(i),action=int((b[i//4]+1)*a[i//4]),effect=expected[i],inputs=[x[i-1:i+1] for x in fields],out=raw[l],target=c[i+1],cost=loss[l],pair=movie[z-1:z+1],future=movie[z+1],test=pp[0],error=err[0]))
    def summarize(v):return [np.array(v)[(k+i)%2::2].mean((0,1)) for i in range(2)]
    cost=np.array(summarize(values)+summarize(held)+summarize(np.array(values)[:,:11]))
    actions=[np.stack([parent.choose(m[None],q)[0] for m,q in zip(M,parent.questions(k,j+1))]) for j,M in enumerate(snaps)]
    return dict(seed=k,cost=cost,values=values,held=held,samples=samples,actions=actions,win=cost[:4,0]<cost[:4,1])
def estimate(rows):
    idx=np.random.default_rng([537,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),effects=[[stat(100*(1-x[:,0]/v)) for v in x.T] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
