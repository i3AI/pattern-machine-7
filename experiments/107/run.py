import numpy as np,json
from pathlib import Path
def near(x,y):
    d=(x*x).sum(1)[:,None]+(y*y).sum(1)-2*x@y.T
    k=min(12,len(y));edge=np.partition(d,k-1,axis=1)[:,k-1,None]
    w=(d<edge).astype(float);w+=(d==edge)*(k-w.sum(1,keepdims=True))/(d==edge).sum(1,keepdims=True)
    return w/k
def run(seed):
    r=np.random.default_rng(seed);step=np.array([-11,1,11,-1]);eye=np.eye(4)
    def episode(n,offset=0):
        v=r.integers(4,size=n);turn=r.choice([-1,1],n)
        loc=np.stack([60-step[v]-step[(v-turn)%4],60-step[v],np.full(n,60)],1)
        x=r.uniform(offset,offset+.3,(n,3,121)).round(4)
        np.put_along_axis(x,loc[:,:,None],1,axis=2)
        return x.reshape(n,-1),np.stack([v,(v+turn)%4,(v-turn)%4],1)
    x,y=episode(512);action=r.integers(3,size=len(x));label=eye[y[np.arange(len(x)),action]]
    def features(a,b):
        pred=np.stack([near(a,x[action==i])@label[action==i] for i in range(3)],1)
        assert np.allclose(pred.sum(2),1)
        return dict(repeat=pred.reshape(len(a),12),straight=pred[:,0],direct=a,last=a[:,-121:],ideal=eye[b].reshape(len(a),12))
    train,truth=episode(96);inputs=features(train,truth);cmd=r.integers(1,3,size=96)
    assert min(np.bincount(cmd)[1:])>=12
    out=dict(seed=seed)
    for name,offset in [('same',0),('shift',.3)]:
        a,b=episode(256,offset);values=features(a,b)
        goal=b[np.arange(len(a)),r.integers(1,3,size=len(a))]
        z=dict(frames=a[:4].tolist(),goal=goal[:4].tolist(),target=b[:4].tolist(),lower=values['repeat'][:4].reshape(-1,3,4).tolist(),lowerAcc=(values['repeat'].reshape(-1,3,4).argmax(2)==b).mean(0).tolist(),models={})
        loc=a.reshape(-1,3,121).argmax(2)
        dirs=(np.diff(loc,axis=1)[:,:,None]==step).argmax(2)
        physics=eye[np.stack([(2*dirs[:,1]-dirs[:,0])%4,dirs[:,0]],1)]
        assert np.array_equal(physics,eye[b[:,1:]])
        for k in [*inputs,'physics']:
            p=physics if k=='physics' else np.stack([near(values[k],inputs[k][cmd==i])@eye[truth[cmd==i,i]] for i in (1,2)],1)
            choice=p[np.arange(len(a)),:,goal].argmax(1)
            z['models'][k]=dict(error=((p-eye[b[:,1:]])**2).mean(),accuracy=(p.argmax(2)==b[:,1:]).mean(),success=(b[np.arange(len(a)),choice+1]==goal).mean(),outputs=p[:4].round(5).tolist(),choice=choice[:4].tolist())
        out[name]=z
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2100,2120)]))
