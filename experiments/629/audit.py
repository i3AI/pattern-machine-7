from pathlib import Path
import sys,importlib,json
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
module=importlib.import_module('experiments.629.run')
from pm7.integrated.r629.loop import *
here=module.here
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
def probe():
    y=module.src.world(0)[:128]*4-2
    r=np.random.default_rng([627,0])
    for d in (8,32,64):r.normal(size=(d+1,4))
    for t,p,q,c,h,alt,paths in stream(y,0):
        u=r.random((392,4));r.random((49,4))
        a=paths[0];x=inputs(y,t).reshape(-1,8)
        shift=np.roll(c[0].reshape(49,32),24,axis=0).reshape(-1,4)
        eq(alt,np.where(2*u<1+np.tanh(add(np.c_[x,shift])@a.lower.W),1.,-1.))
        eq(p[6],add(np.c_[alt,shift])@a.local.W)
        if t==127:
            for cut in (124,126):
                z=y.copy();z[cut:]+=4
                other=list(stream(z,0))[-1]
                eq(c,other[3])
                if cut==126:
                    eq(p.reshape(7,49,8,4)[:,:,:4],other[1].reshape(7,49,8,4)[:,:,:4])
            break
        if t!=15:continue
        for layer,j,truth in [(a.lower,4,low(y,t)),(a.parent,32,np.random.default_rng(111).normal(size=(49,32)))]:
            from copy import deepcopy
            obj=deepcopy(layer)
            head=a.top if j==32 else a.local
            bit=a.code if j==32 else a.bits
            pred=h[0] if j==32 else p[0]
            W=head.W if j==32 else np.vstack([head.W[:4],head.W[-1:]])
            obj.learn(bit,pred,truth,W)
            err=lambda v:((v-truth)**2).mean(1)
            val=np.stack([err(pred-bit[:,i,None]*W[i])-err(pred) for i in range(4)],1)
            grad=layer.x.T@((bit-layer.mean)*val)/len(bit)
            eq(obj.m,.9*layer.m+.1*grad);eq(obj.v,.999*layer.v+.001*grad**2)
def check(k,row,scores):
    z=module.src.world(k);y=4*(z-.5)
    prev=np.zeros((6,49,32));values=[];worst=-np.inf
    for t,p,q,c,h,alt,paths in stream(y,k):
        prev[3]=np.roll(prev[3],24,axis=0)
        eq(c,prev.reshape(6,392,4));prev=h.copy()
        eq(paths[1].lower.x,paths[2].lower.x);eq(h[4],q[4].reshape(49,32))
        for i,path in enumerate(paths):
            eq(p[i],add(path.row)@path.local.W)
            if i in (0,1,3,5):eq(h[i],add(path.code)@path.top.W)
        if t%24>=19:continue
        truth=low(z,t)
        e=(p/4+.5-truth)**2
        values.append(np.r_[e.mean((1,2)),((q-c)**2).mean((1,2)),(alt!=q[0]).mean()])
        delta=(e[0]-e[1]).mean(1)
        if t>=384 and delta.max()>worst:worst=delta.max();fail=t
        for s in row['samples']:
            if s['t']!=t:continue
            j,l=s['j'],s['l'];i=8*j+l;eq(delta[i],delta.max())
            for key,v in dict(frames=z[t-3:t+1],future=z[t-1+2*int(l>=4)],x=inputs(y,t)[j],c=c[:,i],allbits=q.reshape(6,49,8,4)[:,j],code=[paths[a].code[j] for a in (0,1,3)],next=h[:,j],alt=alt[i],pred=p[:,i]/4+.5,target=truth[i]).items():eq(s[key],v)
    eq(scores,values);assert fail==row['samples'][-1]['t']
    avg=scores.reshape(6,32,14).mean(1)
    a,b=avg[k%2::2],avg[1-k%2::2]
    eq(row['cost'],np.vstack([a,b,a[1:].mean(0),b[1:].mean(0)]))
if __name__=='__main__':
    probe()
    rows=json.load(open(here/'results.json'));scores=np.load(here/'scores.npy')
    eq(scores[:,:,2],np.load(here.parent/'627'/'scores.npy')[:,:,0])
    with ProcessPoolExecutor(3) as pool:list(pool.map(check,range(12),rows,scores))
    v=np.array([r['cost'] for r in rows]);eq([r['win'] for r in rows],v[:,6:,0]<v[:,6:,1])
    idx=np.random.default_rng([629,2]).choice(12,(50000,12))
    for i,s in enumerate(json.load(open(here/'estimates.json'))):
        a=v[:,6+i]
        d=np.column_stack([a[:,j]-a[:,0] for j in range(7)]+[a[:,2]-a[:,1]])
        eq(s,np.stack([d.mean(0),*np.quantile(d[idx].mean(1),[.025,.975],axis=0),(d>0).sum(0),d.min(0),d.argmin(0)],1))
    print('629 feedback timing, gradients, forecasts, intervention, fast comparison, intervals verified')
