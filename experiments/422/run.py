from banks import *
from pm7.hierarchy_v1 import Unit
from pm7.channel_v1 import means
from pm7.address_v1 import private,Links
here=Path(__file__).resolve().parent
def run(seed):
    rng=np.random.default_rng([seed,421])
    a=world(seed)[2];x,y,b,_=probes(rng,a)
    from pm7.request_v1 import Request
    n=len(a);i=np.arange(n);d=np.column_stack([a,b])
    c=rng.choice([-2.,-1.,1.,2.],(n,2))
    t=c*d+rng.normal(0,.05,c.shape)
    noisy=(i[:,None]//256%2)==np.arange(2)
    local=c*(d+rng.normal(size=c.shape)*np.where(noisy,1.2,.1))
    _,history=encode(x,y,8)
    z=np.vstack([v[0] for v in history]);p=np.vstack([v[1] for v in history])
    g=(z[:,:4,None]*(z[:,None,4:]-p[:,None,:])).reshape(len(a),16)
    mu,basis=private(g,4096)
    raw=means(g,8,np.arange(7,len(a)))-mu
    raw=np.vstack([np.zeros((7,16)),raw]);h=raw@basis
    links=Links();w=[];inp=[];out=[];demo=[]
    u=slice(4096,6144)
    for j in range(2):
        links.register(j,h[u],c[u,j]*t[u,j])
        demo.append([*h[4096],c[4096,j],t[4096,j],c[4096,j]*t[4096,j],*links.routes[j]])
        tr=slice(6144+j,10240,2)
        rows=[np.column_stack([c[:,j],c[:,j]*m]) for m in (links.send(j,h)[:,0],h[:,0])]
        weights=[fit(r[tr],t[tr,j]) for r in rows]
        inp.append(rows);w.append(weights);out.append(np.column_stack([r@v for r,v in zip(rows,weights)]))
    both,shared=np.stack(out,2).transpose(1,0,2)
    gain,surprise=Request(),Request(False)
    logs=[];pred=[]
    def choose(v):return int(v[1]>v[0]) if v[0]!=v[1] else int(rng.integers(2))
    for q in range(10240,n):
        bids=gain.bids(c[q]);s=surprise.bids(c[q])
        explore=rng.random()<1/16
        picks=[int(rng.integers(2)) if explore else choose(bids),choose(s),choose(c[q]**2),q%2]
        def send(j):return np.where(np.arange(2)==j,both[q],local[q])
        chosen=[send(j) for j in picks]
        gain.observe(c[q],local[q],chosen[0],t[q],picks[0])
        surprise.observe(c[q],local[q],chosen[1],t[q],picks[1])
        oracle=choose((local[q]-t[q])**2-(both[q]-t[q])**2)
        pred.append(chosen+[shared[q],local[q],both[q],send(oracle)])
        logs.append([*c[q],*t[q],*bids,*s,*picks,int(explore),*local[q],*both[q],*shared[q]])
    pred=np.array(pred);err=(pred-t[10240:,None])**2;score=err.mean(0)
    gates=(score<=.9*np.minimum(score[2],score[3])).all(1)&(score.sum(1)<=.9*score[4].sum())
    def example(l):
        q=int(l+10240)
        return dict(t=q,x=x[:,8*q],y=y[:,8*q],local=history[q//64][2][q%64,:,0],z=z[q],upper=p[q],private=h[q],inputs=[[m[q] for m in r] for r in inp],pred=pred[l],target=t[q])
    return dict(seed=seed,demo=demo,weights=w,score=score,passes=bool(gates[0]),simple=bool(gates[1]),beats=bool(score[0].sum()<=.95*score[1].sum()),examples=[example(l) for l in [0,256,384,err[:,0].sum(1).argmax()]],log=logs)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(42200,42220)],default=lambda x:x.tolist(),allow_nan=False))
