import numpy as np,json
from pathlib import Path
from itertools import product
patterns=np.array(list(product([0.,1.],repeat=4)))
def scene(rng,kind,control):
    train=kind=='train';long=kind=='far';B=32 if train else 128
    width=56 if long else 24;T=24*192 if train else 3*width
    green=2*rng.integers(width//2,size=B)+int(not train)
    delay=rng.choice([25,31,39] if long else [4,6,8,10] if train else [5,7,9],size=B)
    blue=(green+delay)%width
    # Use odd cells for green, odd delays produce even blue positions.
    start=green-rng.integers(1,4 if train else 9,size=B)
    dot=(start+np.arange(T)[:,None])%width
    G=dot==green;D=dot==blue
    bright=rng.integers(2,size=dot.shape)
    noise=rng.integers(2,size=dot.shape)
    if not train:
        bright=np.column_stack([bright,bright^G]);noise=np.tile(noise,(1,2))
        G=np.tile(G,(1,2));D=np.tile(D,(1,2))
    assert np.all(G.sum(0)==D.sum(0))
    y=np.zeros_like(bright)
    for j in range(y.shape[1]):y[D[:,j],j]=1+(noise[D[:,j],j] if control else bright[G[:,j],j])
    X=np.zeros((*G.shape,16))
    X[:,:,1]=~D;X[:,:,2]=~G
    np.put_along_axis(X,(4+4*bright+2*G+D)[:,:,None],1,axis=2)
    assert np.allclose(X@patterns,np.stack([bright,1-bright,np.ones_like(G),np.ones_like(G)],2))
    return dict(x=X,g=G,d=D,y=y,width=width,dot=dot,bright=bright,green=green,blue=blue)
def sigmoid(x):return 1/(1+np.exp(-x))
def init(seed,kind):
    rng=np.random.default_rng(seed+93000)
    def W(n,m):return rng.normal(0,1/np.sqrt(n),(n,m))
    p=dict(A=W(4,12))
    if kind=='gru':p.update(Z=W(21,16),H=W(21,8),R=W(9,3))
    else:p.update(U=W(13,2),V=W(14,12),R=W(13,3))
    return p
def bias(x):return np.concatenate([x,np.ones((*x.shape[:-1],1))],-1)
def forward(p,kind,h,X,G):
    hidden=patterns@p['A'];f=bias(X@np.maximum(0,hidden))
    saved=[];outs=[];gates=[]
    if kind!='gru':
        uv=f@p['U'];v=np.tanh(uv[:,:,1:])
        gate=sigmoid(uv[:,:,:1]) if kind=='learn' else G[:,:,None].astype(float) if kind=='given' else np.full_like(v,.15 if kind=='fixed' else 1.)
    for j,x in enumerate(f):
        if kind=='gru':
            inp=np.column_stack([x,h]);zr=sigmoid(inp@p['Z']);z=zr[:,:8];r=zr[:,8:]
            inp2=np.column_stack([x,r*h]);u=np.tanh(inp2@p['H'])
            saved.append((h,inp,zr,inp2,u))
        else:
            z=gate[j];u=v[j];saved.append(h)
        h=h+z*(u-h);outs.append(h);gates.append(z.mean(1))
    states=np.stack(outs)
    if kind=='gru':top=bias(states);mid=None
    else:
        mid=np.concatenate([f,states],-1);top=bias(np.tanh(mid@p['V']))
    logits=top@p['R'];q=np.exp(logits-logits.max(-1,keepdims=True));q/=q.sum(-1,keepdims=True)
    return h,q,np.array(gates),(hidden,f,saved,top,mid,None if kind=='gru' else (gate,v))
def flat(x):return x.reshape(-1,x.shape[-1])
def backward(p,kind,X,y,q,cache):
    hidden,f,saved,top,mid,extra=cache
    d=(q-np.eye(3)[y])/y.size
    grad={'R':flat(top).T@flat(d)};dt=d@p['R'][:-1].T
    if kind=='gru':
        df=np.zeros_like(f);dh=dt
        grad['Z']=np.zeros_like(p['Z']);grad['H']=np.zeros_like(p['H'])
    else:
        gate,v=extra
        du=dt*(1-top[:,:,:-1]**2);grad['V']=flat(mid).T@flat(du)
        dmid=du@p['V'].T;df=dmid[:,:,:13];dh=dmid[:,:,13:];dg=np.zeros((*y.shape,2))
    future=0
    for j in range(len(X)-1,-1,-1):
        a=dh[j]+future
        if kind=='gru':
            old,inp,zr,inp2,u=saved[j];z=zr[:,:8];r=zr[:,8:]
            val=a*z*(1-u*u);grad['H']+=inp2.T@val
            b=val@p['H'].T
            gategrad=np.column_stack([a*(u-old),b[:,13:]*old])*zr*(1-zr)
            grad['Z']+=inp.T@gategrad;c=gategrad@p['Z'].T
            df[j]=b[:,:13]+c[:,:13]
            future=a*(1-z)+b[:,13:]*r+c[:,13:]
        else:
            z=gate[j];u=v[j]
            if kind=='learn':dg[j,:,:1]=a*(u-saved[j])*z*(1-z)
            dg[j,:,1:]=a*z*(1-u*u);future=a*(1-z)
    if kind!='gru':
        grad['U']=flat(f).T@flat(dg);df+=dg@p['U'].T
    grad['A']=patterns.T@((flat(X).T@flat(df[:,:,:12]))*(hidden>0))
    return grad
def fit(seed,kind,s):
    p=init(seed,kind)
    m,v=[{k:np.zeros_like(a) for k,a in p.items()} for _ in range(2)]
    h=np.zeros((32,8 if kind=='gru' else 1))
    losses=[]
    for t in range(1,193):
        sl=slice(24*(t-1),24*t);X=s['x'][sl];y=s['y'][sl]
        h,q,_,cache=forward(p,kind,h,X,s['g'][sl])
        losses.append(-np.log(np.take_along_axis(q,y[:,:,None],2)).mean())
        grad=backward(p,kind,X,y,q,cache)
        for k,g in grad.items():
            m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
            p[k]-=.01*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)
    return p,losses
def evaluate(p,kind,s):
    h=np.zeros((256,8 if kind=='gru' else 1))
    _,q,g,_=forward(p,kind,h,s['x'],s['g'])
    y=s['y'];d=s['d'];green=s['g'];best=q.argmax(2);ok=best==y
    pair=(ok[:,:128]&ok[:,128:])[d[:,:128]]
    return dict(paired=pair.mean(),direction=(q[d][:,1:].argmax(1)+1==y[d]).mean(),
        mass=np.take_along_axis(q[d],y[d,None],1).mean(),false=(best[~d]!=0).mean(),accuracy=ok.mean(),
        write=g[green].mean(),other=g[~green].mean(),examples=q[:,[0,128,1,129]].transpose(1,0,2).round(5).tolist(),
        gates=g[:,[0,128,1,129]].T.round(5).tolist())
def world(seed,control):
    rng=np.random.default_rng(seed)
    train=scene(rng,'train',control)
    tests={k:scene(rng,k,control) for k in ['near','far']}
    out={}
    for k,s in tests.items():
        ex=[]
        for j in [0,128,1,129]:
            i=j%128
            ex.append(dict(green=int(s['green'][i]),blue=int(s['blue'][i]),dot=s['dot'][:,i].tolist(),
                     bright=s['bright'][:,j].tolist(),actual=s['y'][:,j].tolist()))
        out[k]=dict(examples=ex,width=s['width'],models={})
    for kind in ['learn','fixed','none','given','gru']:
        p,losses=fit(seed,kind,train)
        for k,s in tests.items():
            out[k]['models'][kind]=dict(**evaluate(p,kind,s),params=sum(a.size for a in p.values()),loss=[losses[0],losses[-1]])
    return out
if __name__=='__main__':
    (Path(__file__).with_name('results.json')).write_text(json.dumps([dict(seed=i,signal=world(i,False),control=world(i,True)) for i in range(1500,1520)]))
