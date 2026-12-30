from probes import world, np,json,Path
from motion import world as rotate,Unit
from pm7.future_v1 import Future
from pm7.phase_v1 import fit
here=Path(__file__).resolve().parent

def data(seed,motion):
    if motion:
        frames,_,dial,_,_=rotate(seed)
        return frames[:-1].transpose(1,0,2),frames[1:].transpose(1,0,2),dial[:,None],1,128,160,192
    x,y,_,state,_=world(seed)
    return x,y,state,8,80,96,96

def codes(x,y,k,seed):
    low=[[cls(x.shape[-1],y.shape[-1],1) for _ in range(8)] for cls in [Future,Unit]]
    top=[Future(4,4,2),Unit(4,4,2),Future(4,4,2,np.random.default_rng(seed))]
    out=[];local=[]
    for start in range(0,x.shape[1],64*k):
        sl=slice(start,start+64*k)
        inputs=[];forecasts=[]
        for layer in low:
            rows=[unit.observe(a[sl],b[sl]) for unit,a,b in zip(layer,x,y)]
            inputs.append(np.column_stack([r[0].reshape(64,k).mean(1) for r in rows]))
            forecasts.append(np.stack([r[3].reshape(64,k,-1) for r in rows],1))
        z=[u.observe(a[:,:4],a[:,4:]) for u,a in zip(top,inputs+[inputs[0]])]
        out.append(np.column_stack([r[0] for r in z]+[z[0][2]]))
        local.append((inputs,forecasts,[r[3] for r in z]))
    m=np.vstack(out)
    h=np.lib.stride_tricks.sliding_window_view(np.pad(m,((7,0),(0,0))),8,axis=0).mean(2)
    return np.split(h,[2,4,6],axis=1),local

def evaluate(seed,motion):
    x,y,state,k,start,end,test=data(seed,motion)
    n=len(state);rng=np.random.default_rng([seed,399])
    a=rng.normal(size=n-4);target=a*state[4:,0]+rng.normal(0,.05,n-4)
    m,local=codes(x,y,k,seed)
    m.extend([np.empty((n,0)),state])
    tr=slice(start*64,end*64-4);te=slice(test*64,n-4)
    X=[np.column_stack([a,a[:,None]*z[:-4]]) for z in m]
    w=[fit(z[tr],target[tr]) for z in X]
    pred=np.column_stack([z[te]@v for z,v in zip(X,w)])
    loss=(pred-target[te,None])**2;s=loss.mean(0)
    def example(i):
        t=int(test*64+i);b,j=divmod(t,64);u,p,q=local[b]
        sl=slice(t*k,(t+1)*k)
        return dict(t=t,x=x[:,sl],y=y[:,sl],local=[v[j] for v in p],upper=[v[j] for v in q],z=[v[j] for v in u],inputs=[v[t] for v in X],pred=pred[i],target=target[t])
    def gate(i):return bool(s[i]<=.8*s[4] and s[i]<=.9*s[2] and s[i]<=1.25*s[3]+.01)
    return dict(score=s,log=np.column_stack([target[te],pred]),weights=w,examples=[example(i) for i in [0,128,len(pred)-1,loss[:,0].argmax()]],passes=gate(0),persistent=gate(1),beats=bool(s[0]<=.9*s[1]),known=bool(s[5]<=.8*s[4]))
def run(seed):
    rows=[evaluate(seed,v) for v in [False,True]]
    return dict(seed=seed,rows=rows,**{k:all(t[k] for t in rows) for k in ['passes','persistent','beats','known']})
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(39900,39920)],default=lambda x:x.tolist(),allow_nan=False))
