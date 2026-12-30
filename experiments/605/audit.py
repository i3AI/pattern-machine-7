from run import *
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
old=json.load(open(here.parent/'603'/'results.json'))
for k,row in enumerate(rows):
    v=src.world(k)[0];ids=np.repeat(np.array(old[k]['history'])[:48,3],12,0)
    G=[np.eye(8)];H=[np.zeros((8,8))]
    for j in range(3):
        a=v[:576][ids==j];b=v[1:577][ids==j]
        G.append(np.eye(8)+a.T@a);H.append(a.T@b)
    r=np.random.default_rng([605,k]);i=r.integers(27,size=8);j=r.integers(25,size=8)
    f=visual.world(k)
    patches=np.stack([4*f[:,i+di,j+dj]-2 for di in (0,1) for dj in range(4)],2)
    z=np.vstack([a for t in range(0,1152,192) for a in (patches[t:t+192],v[576+t:768+t])])
    q=r.normal(size=(2303,8,8,8));q/=np.linalg.norm(q,axis=3,keepdims=True)
    D={};w=np.zeros(7);past=np.full((8,6),3,int);loss=[];weights=[]
    for t,x in enumerate(z[:-1]):
        y=z[t+1]
        opts=np.stack([x@np.linalg.solve(g,h) for g,h in zip(G,H)]+[x,2*x-z[max(0,t-1)]])
        keys=[[tuple(p[6-l:]) for p in past] for l in range(7)]
        A=np.array([[D.setdefault(key,np.ones(5)) for key in group] for group in keys])
        P=A/A.sum(2,keepdims=True)
        a=np.exp(w-w.max());a/=a.sum();weights.append(a)
        probs=np.stack([np.average(P,axis=0,weights=a),P[0],P[1],P[6]])
        forecast=np.einsum('mij,jik->mik',probs,opts[1:])
        win=np.sum((opts[1:]-y)**2,2).argmin(0)
        p=np.concatenate([forecast,opts[-2:],opts[:1],opts[win+1,np.arange(8)][None]])
        true=(q[t]@y[...,None])[...,0];act=(q[t]@p[...,None])[...,0].argmax(2)
        reg=true.max(1)-true[np.arange(8),act]
        loss.append([((p-y)**2).mean((1,2)),reg.mean(1)])
        for e in row['samples']:
            if e['t']==t:
                b=e['site']
                for name,val in dict(x=z[t-1:t+1,b],winner=past[b],target=y[b],pred=p[:,b],prob=probs[:,b],options=opts[1:,b],true=true[b],pick=act[:,b],depth=a).items():eq(e[name],val)
        for j in range(4):
            m=win==j-1 if j else np.ones(8,bool)
            G[j]+=x[m].T@x[m];H[j]+=x[m].T@y[m]
        past=np.column_stack([past[:,1:],win])
        for l,group in enumerate(keys):
            w[l]=.99*w[l]+np.log(P[l,np.arange(8),win]).mean()
            for key,b in zip(group,win):D[key][b]+=5
    eq(loss,row['loss'])
    for n in range(6):
        g=[t for h in range(4,12) if (2 if h%2 else (h//2+k)%2)==n%3 for t in range(192*h,192*h+(16 if n>=3 else 191))]
        eq(np.array(loss)[g].mean(0),row['cost'][n]);eq(np.array(weights)[g].mean(0),row['depth'][n])
        assert row['samples'][2*n]['t']==g[0] and row['samples'][2*n+1]['t'] in g
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([605,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,2,4)):
    for j in range(6):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
