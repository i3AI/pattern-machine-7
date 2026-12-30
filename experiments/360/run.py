from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.growth_v1 import Space,fit,bias

def rotation(t):
    a=t*np.pi/48
    r=np.eye(16)
    r[:6,:6]=np.kron(np.eye(3),[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return r

def world(seed,move):
    g=np.random.default_rng(seed)
    mix=np.linalg.qr(g.normal(size=(16,16)))[0]
    units=[Space('Evidence',np.empty((16,0))) for _ in range(6)]
    frames=np.repeat(np.eye(16)[None],6,axis=0)
    def sensor(n):
        b=g.normal(size=(n,16))
        return b,b@mix+g.normal(0,.025,b.shape)
    def learn(i):
        b,x=sensor(1536)
        a=g.choice([-1,1],len(b))
        y=a*(a*b[:,i]+g.normal(0,.08,len(a)))
        assert i<6 or np.allclose((b@R.T)[:,i],b[:,i])
        for u,F in zip(units,frames):
            z=x@F
            u.learn(z[:1024],y[:1024],z[1024:],y[1024:])
    for i in range(6):learn(i)
    U=units[4].U.copy()
    assert U.shape[1]==6
    C=np.zeros((6,6));offset=[]
    for i,w in enumerate(units[4].readers):
        C[:len(w)-1,i]=w[:-1];offset.append(w[-1])
    prev=np.eye(16);_,last=sensor(128)
    def eig(x):return np.linalg.eigh(x.T@x)[1][:,::-1]
    def align(x,y):
        u,_,v=np.linalg.svd(x.T@y)
        return u@v
    log=[];examples=[]
    for t in range(1,25):
        R=rotation(t*move)
        _,current=sensor(128)
        v,w=eig(current),eig(last)
        frames[1]=(v*np.where((v*w).sum(0)>=0,1,-1))@w.T@frames[1]
        last=current
        anchor=g.normal(size=(128,16))
        before=anchor@prev@mix+g.normal(0,.025,anchor.shape)
        after=anchor@R@mix+g.normal(0,.025,anchor.shape)
        frames[2]=align(after,before)@frames[2]
        frames[3]=align(after,before[g.permutation(128)])@frames[3]
        b,x=sensor(128)
        signs=g.choice([-1,1],(128,6))
        old=signs*(signs*(b@R.T)[:,:6]+g.normal(0,.08,(128,6)))
        frames[4]=fit(x,(old-offset)@np.linalg.inv(C))@U.T+np.eye(16)-U@U.T
        frames[5]=mix.T@R.T@mix
        assert np.allclose(anchor@R@mix@frames[5],anchor@mix)
        prev=R
        if t in [4,12,20]:learn(len(units[0].readers))
        n=len(units[0].readers)
        b,x=sensor(512)
        action=g.choice([-1,1],(512,n))
        y=action*(b@R.T)[:,:n]+g.normal(0,.08,(512,n))
        p=np.stack([np.column_stack([u.predict(x@F,i) for i in range(n)])*action for u,F in zip(units,frames)],1)
        loss=(p-y[:,None])**2
        log.append(dict(error=loss.mean(0),width=[u.U.shape[1] for u in units]))
        if t in (4,12,20,24):
            for j in (0,n-1):
                for i in (0,loss[:,2,j].argmax()):
                    examples.append(dict(t=t,skill=j,x=x[i],action=action[i,j],truth=y[i,j],pred=p[i,:,j],loss=loss[i,:,j],codes=[x[i]@F@u.U for u,F in zip(units,frames)]))
    return dict(log=log,examples=examples),x,p,y

def run(seed):
    a,x,p,y=world(seed,0);b,z,q,v=world(seed,1)
    assert np.array_equal(x,z) and np.array_equal(p[:,:2],q[:,:2]) and np.array_equal(y[:,6:],v[:,6:])
    bound=((y[:,:6]-v[:,:6])**2).mean()/4
    end=np.stack([w['log'][-1]['error'] for w in [a,b]])
    score=np.stack([end[:,:,:6].mean(2),end[:,:,6:].mean(2)],2)
    assert np.all(score[:,:2,0].mean(0)>=bound-1e-10)
    gates=[np.all(score[:,2]<=score[:,5]+.03),score[1,2,0]<=.25*score[1,0,0],score[1,2,0]<=.25*score[1,3,0]]
    return dict(seed=seed,worlds=[a,b],score=score,bound=bound,gates=gates,passes=bool(all(gates)),labels=bool(np.all(score[:,4]<=score[:,5]+.03)))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(36000,36020)],default=lambda x:x.tolist(),allow_nan=False))
