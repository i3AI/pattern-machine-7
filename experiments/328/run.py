import numpy as np,json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.context_v2 import moments,predictive,update,State

def run(seed):
    rng=np.random.default_rng(seed)
    n=6*2048
    def frame():return np.linalg.qr(rng.normal(size=(8,8)))[0]
    signs=rng.choice([-1,1],(2,n,2))
    latent=rng.normal(size=(2,n,8))
    rho=np.array([.85,-.75])
    for t in range(1,n):
        latent[:,t,:2]=rho*latent[:,t-1,:2]+np.sqrt(1-rho**2)*latent[:,t,:2]
    latent[:,:,2:4]=.12*signs
    latent[:,:,4:]*=np.linspace(.4,1.1,4)
    x=latent@np.stack([frame(),frame()])
    effects=signs.prod(0)
    a=rng.choice([-1,1],n)
    lag=rng.permutation([5,13])
    g=rng.choice([-1,1],size=(n,2)).astype(float)
    for j,h in enumerate(lag):g[h:,j]=a[:-h]*effects[:-h,j]
    g+=rng.normal(0,.1,g.shape)
    random=np.stack([frame()[:,:4],frame()[:,:4]])
    def tick(b):return slice(2048*b,2048*(b+1))
    changing=random
    for b in range(4):
        sl=tick(b)
        def train(Q):
            return np.stack([update(x[j,sl],a[sl],g[sl],None if Q is None else x[1-j,sl]@Q[1-j]) for j in range(2)])
        fixed=train(random)
        changing=train(changing)
        local=train(None)
        if not b:assert np.array_equal(changing,fixed)
        if b==3:
            assert not np.allclose(changing@changing.transpose(0,2,1),fixed@fixed.transpose(0,2,1))
            if seed==32800:
                z=x[0,sl]
                s=State(8,2,16)
                for u,v,w in zip(z,a[sl],g[sl]):s.observe(u,v,w)
                direct=moments(z,a[sl],g[sl])
                assert np.allclose(s.B,direct.B) and np.allclose(s.C,direct.C)
                c=x[1,sl]@random[1]
                contextual=moments(z,a[sl],g[sl],c)
                for j in range(16):
                    cross=sum(np.outer(z[i],np.outer(g[sl][i+j+1]*a[sl][i],c[i]).ravel()) for i in range(2032))
                    assert np.allclose(cross,contextual.B[:,18*j+10:18*(j+1)])
    practice,test=tick(4),tick(5)
    G=rng.normal(size=(2032,2))
    G/=np.linalg.norm(G,axis=1,keepdims=True)
    value=(G*effects[test][:-16]).sum(1)
    rows=[];example=[];losses=[]
    for Q in [changing,fixed,local,random,np.stack([np.eye(8)]*2)]:
        messages=x[:,8192:]@Q
        u,v=messages
        pair=(u[:,:,None]*v[:,None,:]).reshape(4096,-1)
        trainX=pair[:2048]
        testX=pair[2048:-16]
        s=moments(trainX,a[practice],g[practice])
        d=s.d
        near=[]
        for j in range(2):
            lower=moments(x[j,practice],a[practice],g[practice])
            y=messages[j,2048:-16]@lower.decoder(Q[j])[:,:8]
            near.append(y)
        near=np.array(near)
        record=dict(near=float(((near-x[:,10241:12273])**2).mean()),methods=[])
        samples=[]
        for H in [np.eye(d),predictive(s,2)]:
            F=s.decoder(H)
            delays=np.square((trainX[:-16]@H@F).reshape(-1,16,d+2)[:,:,d:]).mean(0).argmax(0)+1
            z=testX@H
            effect=(z@F).reshape(-1,16,d+2)[:,:,d:].sum(1)
            pick=np.where((G*effect).sum(1)>=0,1,-1)
            loss=np.abs(value)-value*pick
            losses.append(loss)
            record['methods'].append(dict(regret=loss.mean(),delay=delays))
            samples.append((effect,pick,loss,z))
        rows.append(record)
        example.append((messages[:,2048:-16],near,samples))
    def show(i):
        return dict(i=i,x=x[:,10240+i],actual=x[:,10241+i],truth=effects[10240+i],goal=G[i],
            outputs=[dict(msg=m[:,i],near=p[:,i],pairs=[[e[i],k[i],l[i]] for e,k,l,z in samples],upper=samples[1][3][i]) for m,p,samples in example])
    cases=[show(i) for i in [0,losses[1].argmax(),(losses[4]-losses[0]).argmax()]]
    raw,upper=np.array(losses).mean(1).reshape(5,2).T
    for j,r in enumerate(rows):
        ok=[np.array_equal(v['delay'],lag) for v in r['methods']]
        r['local']=bool(raw[j]<=min(raw[4]+.08,.5*raw[3],.12) and ok[0])
        r['recursive']=bool(upper[j]<=min(raw[j]+.05,.12) and ok[1])
    return dict(seed=seed,lag=lag,models=rows,examples=cases,adaptive=bool(raw[0]+.05<=min(raw[1:3])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(32800,32820)],default=lambda x:x.tolist(),allow_nan=False))
