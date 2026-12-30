from pathlib import Path
import sys,json,numpy as np,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.separate_v1 import basis,Field
from pm7.plasticity_v1 import Queue
assign=runpy.run_path(str(here.parent/'336/run.py'))['assignments']

def data(seed):
    g=np.random.default_rng(seed)
    pair=np.r_[np.zeros(4096,int),np.tile(np.repeat([0,1,2],4096),4),np.full(8192,3),np.repeat([0,1,2],2048)]
    n=len(pair)
    modes=np.stack((pair//2,pair%2),1)
    speed=np.array([[.4,.55,.7,.85],[1.8,1.95,2.1,2.25]])
    angles=g.uniform(0,2*np.pi,(2,4))+np.cumsum((1-2*modes[:,:,None])*speed+g.normal(0,.16,(n,2,4)),axis=0)
    sources=np.stack((np.cos(angles),np.sin(angles)),3).reshape(n,16)
    rot=np.linalg.qr(g.normal(size=(16,16)))[0]
    field=sources@rot
    delta=angles[:,:,0]+modes*np.pi/2
    phase=delta[:,0]-delta[:,1]
    E=np.stack([np.cos(phase),np.sin(phase)],1)
    complex_pair=(sources[:,[0,8]]+1j*sources[:,[1,9]])*(1j**modes)
    assert np.allclose(E[:,0]+1j*E[:,1],complex_pair[:,0]*complex_pair[:,1].conj())
    a=g.choice([-1,1],n)
    G=g.normal(0,.10,(n,2));G[9:]+=E[:-9]*a[:-9,None]
    goal=g.uniform(0,2*np.pi,n)
    U=np.stack([np.cos(goal),np.sin(goal)],1)
    return field,rot,pair[4096:],E[4096:],a[4096:],G[4096:],U[4096:]

def run(seed):
    field,rot,pair,E,a,G,U=data(seed)
    V=basis(field[:4096])
    overlap=np.linalg.norm(rot[:8]@V[:,:8])**2/8
    if seed==33800:
        lag=sum(np.outer(f,g) for f,g in zip(field[1:4096],field[:4095]))
        assert np.allclose(V.T@(lag+lag.T)@V,np.diag(np.linalg.eigvalsh(lag+lag.T)[::-1]))
    raw=field[4096:]
    frames=[V,np.eye(16),rot.T,rot.T,None]
    inputs=[]
    for f in frames:
        if f is None:inputs.append(np.stack([raw]*2))
        else:
            assert np.allclose(raw@f@f.T,raw)
            inputs.append((raw@f).reshape(-1,2,8).transpose(1,0,2))
    labels=[assign(z) for z in inputs[:3]]+[pair,pair]
    if seed==33800:
        for z,l in zip(inputs[:3],labels):
            assert np.array_equal(assign(z[:,:49152]),l[:49152])
    g=np.random.default_rng([seed,330])
    Q=np.linalg.qr(g.normal(size=(2,8,6)))[0]
    models=[Queue(Q) for _ in range(4)]+[Field(np.linalg.qr(g.normal(size=(2,16,6)))[0])]
    visits=[(j*4096+2032,j*4096+4080) for j in range(9,12)]+[(49152,49216),(55280,57328)]+[(57344+j*2048,57408+j*2048) for j in range(3)]
    def evaluate(ix):
        pred=[];msg=[];near=[]
        for model,x,label,f in zip(models,inputs,labels,frames):
            z,s,p=model.read(x[:,ix],label[ix])
            pred.append(p);msg.append(z)
            near.append(s.mean(0) if f is None else s.transpose(1,0,2).reshape(-1,16)@f.T)
        pred=np.stack(pred);near=np.stack(near)
        choice=np.where((pred*U[ix]).sum(-1)>=0,1,-1)
        val=(E[ix]*U[ix]).sum(1)
        loss=abs(val)-val*choice
        err=((near-raw[ix+1])**2).mean(2)
        def record(j):
            t=ix[j]
            return dict(t=t,x=raw[t],inputs=[x[:,t] for x in inputs],pair=pair[t],label=[l[t] for l in labels],truth=E[t],actual=raw[t+1],goal=U[t],pred=pred[:,j],msg=np.stack(msg)[:,:,j],near=near[:,j],choice=choice[:,j],loss=loss[:,j])
        return np.stack((loss,err),2),record
    saved=[];stats=[]
    for t in range(0,len(pair),64):
        if t>=128:
            ix=np.arange(t-80,t-16)
            y=(a[ix,None,None]*G[ix[:,None]+np.arange(1,17)]).reshape(-1,32)
        for m,x,l in zip(models,inputs,labels):
            m.prepare()
            if t>=128:m.update(x[:,ix],l[ix],x[:,ix+1],y)
        if t==49152:
            pre=[m.count[3] for m in models]
            assert not (pair[:t]==3).any() and pre[3:]==[0,0]
            frozen,record=evaluate(np.arange(t,t+2048))
            saved+=[record(j) for j in (0,frozen[0,:,0].argmax(),(frozen[1,:,0]-frozen[0,:,0]).argmax())]
        ix=np.arange(t,t+64)
        if any(t<b and t+64>start for start,b in visits):
            v,record=evaluate(ix)
            if t==49152:assert np.allclose(v,frozen[:,:64])
            stats.append((ix,v))
            if t in [38912,43008,47104,55360,57344,59392,61440]:saved.append(record(0))
        for m,x,l in zip(models,inputs,labels):m.observe(x[:,ix],l[ix])
    for m,l in zip(models,labels):
        assert np.array_equal(64*m.count+[len(y) for y in m.pending],np.bincount(l[48:-80],minlength=4))
    ids=np.concatenate([i for i,v in stats])
    values=np.concatenate([v for i,v in stats],1)
    windows=np.stack([values[:,(ids>=lo)&(ids<hi)].mean(1) for lo,hi in visits])
    fr=frozen.mean(1);loss=windows[:,:,0]
    gates=np.stack([fr[:,0]<=.12,loss[3]<=.20,loss[4]<=.12,loss[:3].max(0)<=.20,loss[5:].max(0)<=.20,fr[:,1]<=1.1*fr[3,1]+.005],1)
    return dict(seed=seed,overlap=overlap,pre=pre,false=[int((l[48:49136]==3).sum()) for l in labels],accuracy=[(l==pair).mean() for l in labels],windows=windows,frozen=fr,passes=gates.all(1),gates=gates,advantage=bool(fr[0,0]+.05<=fr[1,0]),examples=saved)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(33800,33820)],default=lambda x:x.tolist(),allow_nan=False))
