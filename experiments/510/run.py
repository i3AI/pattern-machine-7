from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r509.relay import receive,bases,decode
from pm7.integrated.r510.route import codes,baseline,route
def world(k):
    r=np.random.default_rng([509,k])
    def orth(n):
        Q,R=np.linalg.qr(r.normal(size=(n,n)))
        return Q*np.sign(R.diagonal())
    z=r.normal(size=(12289,36))
    a=np.repeat([.94,.98],[4,32]);z[1:]*=np.sqrt(1-a*a)
    for i in range(1,len(z)):z[i]+=a*z[i-1]
    mat=[orth(8) for _ in range(8)]
    x=np.stack([np.column_stack([z[:12288,:4],1.4*z[:12288,4+4*j:8+4*j]])@M.T+.25*r.normal(size=(12288,8)) for j,M in enumerate(mat)])
    return x,z,r
def prepare(k):
    x,z,r=world(k)
    v=np.column_stack([receive(s)[1] for s in x])
    mu,P=bases(v[:6144],np.random.default_rng([509,k,1,8]))
    c=(v-mu)@P[0]
    details=codes(v-mu,c)
    mat=[]
    for _ in range(2):
        Q,R=np.linalg.qr(r.normal(size=(4,4)))
        mat.append(Q*np.sign(R.diagonal()))
    a,b=np.random.default_rng([510,k]).choice(8,2,replace=False)
    truth=np.repeat([a,b,a],2048)[:6140]
    shared=z[4:,:4]@mat[0].T+.25*r.normal(size=(len(z)-4,4))
    noise=.25*r.normal(size=(len(z)-4,4))
    sel=slice(6144,12284)
    y=z[6148:12288,4:].reshape(6140,8,4)[np.arange(6140),truth]@mat[1].T+noise[sel]
    base=baseline(c[sel],y)
    shared_pred=decode(c,shared)
    return c[sel],details[sel],truth,y,base,shared[7172:12284],shared_pred
def run(k,data,other,past):
    c,d,truth,y,base,target,pred=data
    error=y-base
    picks,corrections,sc=route(d,error,other,truth)
    output=np.concatenate([base[:,None]+corrections,base[:,None]],1)
    err=((output-y[:,None])**2).mean(2)
    mse=((pred-target)**2).mean()
    np.testing.assert_allclose(mse,past['blocks'][1]['cost'][0][0],rtol=1e-12)
    blocks=[]
    for i,(s,t) in enumerate([(0,2048),(2048,4096),(4096,6140)]):
        tests=[slice(s,s+256),slice(t-1024,t),slice(s,t)]
        samples=[]
        for l in [max(s+128,1028),t-1,max(s,1028)+int((err[max(s,1028):t,0]-err[max(s,1028):t,2]).argmax())]:
            ix=l//32*32-8
            samples.append(dict(t=l+6144,common=c[l],detail=d[l],picks=picks[l],truth=int(truth[l]),
                     scores=sc[l//32],feedback=error[ix],other=other[ix],feedback_t=ix+6144,
                     output=output[l],target=y[l],loss=err[l],shared=pred[l-1028],answer=target[l-1028]))
        blocks.append(dict(samples=samples,cost=[err[j].mean(0) for j in tests],
                     hit=[(picks[j]==truth[j,None]).mean(0) for j in tests],truth=int(truth[s])))
    v=np.mean([b['cost'][1] for b in blocks],0)
    return dict(seed=k,blocks=blocks,shared=mse,win=bool(v[0]<v[2]),other=bool(v[0]<v[1]),choices=picks[::32])
def estimate(rows):
    idx=np.random.default_rng([510,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([[b['cost'] for b in r['blocks']] for r in rows])
    c=np.concatenate([c,c.mean(1,keepdims=True)],1)
    h=np.array([[b['hit'] for b in r['blocks']] for r in rows])
    h=np.concatenate([h,h.mean(1,keepdims=True)],1)
    g=100*(1-c[:,:,:,:1]/c)
    return dict(cost=c.mean(0),hit=h.mean(0),told=stat(100*(1-c[:,3,1,3]/c[:,3,1,4])),
           effects=[[[stat(d) for d in a.T] for a in v.transpose(1,0,2)] for v in g.transpose(1,0,2,3)])
if __name__=='__main__':
    past=json.loads((here.parent/'509/results.json').read_text())
    data=[prepare(k) for k in range(24)]
    rows=[run(k,v,data[(k+1)%24][3]-data[(k+1)%24][4],past[k]) for k,v in enumerate(data)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
