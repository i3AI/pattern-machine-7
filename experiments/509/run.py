from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r509.relay import receive,bases,decode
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
def answer(z,r):
    mat=[]
    for _ in range(2):
        Q,R=np.linalg.qr(r.normal(size=(4,4)))
        mat.append(Q*np.sign(R.diagonal()))
    return np.column_stack([z[4:12292,4*j:4*j+4]@m.T+.25*r.normal(size=(len(z)-4,4)) for j,m in enumerate(mat)])
def run(k):
    x,z,r=world(k)
    ids,held=zip(*(receive(v) for v in x))
    v=np.column_stack(held)
    fits=[bases(v[:6144,:8*n],np.random.default_rng([509,k,1,n])) for n in [2,8]]
    y=answer(z,r)[:12288];target=y[7172:12284]
    blocks=[]
    for n,(mu,models) in zip([2,8],fits):
        a=v[:,:8*n]-mu
        msg=[a@P for P in models]
        pred=np.stack([decode(m,y) for m in msg])
        err=((pred-target)**2).reshape(7,len(target),2,4).mean(3)
        samples=[]
        for i in [0,len(target)-1,int((err[0,:,0]-err[1,:,0]).argmax())]:
            t=7172+i
            samples.append(dict(t=t,x=v[t,:n*8].reshape(n,8),last=[int(ix[ix<=t][-1]) for ix in ids[:n]],
                                code=[m[t] for m in msg],pred=pred[:,i],target=target[i],err=err[:,i]))
        blocks.append(dict(cost=err.mean(1),samples=samples))
    c=blocks[1]['cost']
    return dict(seed=k,blocks=blocks,win=bool(c[0,0]<c[1,0]),private=bool(c[1,1]<c[0,1]))
def estimate(rows):
    idx=np.random.default_rng([509,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([[b['cost'] for b in r['blocks']] for r in rows])
    a=100*(1-c[:,:,:2,None,:]/c[:,:,None,:,:])
    return dict(cost=c.mean(0),effects=[[[[stat(d) for d in m.T] for m in h.transpose(1,0,2)] for h in v.transpose(1,0,2,3)] for v in (a[:,0],a[:,1],a[:,1]-a[:,0])])
if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
