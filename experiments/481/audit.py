from run import *
R=json.loads((here/'results.json').read_text())
assert [q['seed'] for q in R]==list(range(43200,43220))
def solve(x,y):
    return np.linalg.lstsq(np.vstack([x,np.eye(x.shape[1])]),np.vstack([y,np.zeros((x.shape[1],y.shape[1]))]),rcond=None)[0]
for q in R:
    seed=q['seed']
    kind,sign,mix,(h,x,y),(past,cur,target),bridge=inputs(seed)
    assert sorted(kind)==[0]*4+[1]*4 and np.array_equal(kind,q['kind'])
    assert np.allclose(q['receptor'],bridge)
    primary,aux,*_=prev.world(seed)
    _,_,_,(a,b,_),(c,d,e)=generate(seed)
    u=np.vstack([aux,b[0]]);v=np.vstack([primary,a[0]])
    for j in range(8):
        mask=np.isfinite(v[:,j])
        assert np.allclose(solve(u[mask],v[mask,j,None]).ravel(),bridge[j])
    assert np.allclose(np.where(np.isfinite(c[:,16]),c[:,16],d[:,16]@bridge.T),cur)
    assert np.array_equal(e[:,17:],target)
    assert np.allclose(past,np.repeat(past[::8],8,axis=0))
    assert np.allclose(target[::8],target[4::8])
    for k in range(2):
        change=target[np.arange(len(target))^(k+1)]-target
        assert np.max(abs(change[:,kind!=k]))<1e-10
        assert np.allclose(np.linalg.norm(change[:,kind==k],axis=2),1.5)
    assert np.array_equal(h[1:,1:-8],h[:-1,9:]) and np.array_equal(h[1:,-8:],x[:-1])
    for lag in range(8):assert np.array_equal(y[:-lag-1,lag],x[lag+1:])
    F=solve(h,x);err=x-h@F
    full=solve(np.column_stack([h,x]),y.reshape(len(y),64))
    base=solve(h,y.reshape(len(y),64))
    model=q['model'];vec=np.array(model['vec']);groups=np.array(model['ids'])
    assert np.allclose(F,model['forecast']) and np.allclose(full,model['full']) and np.allclose(base,model['prior'])
    for k,z in enumerate([None,x,err]):
        L=full[-8:] if z is None else solve(z-z.mean(0),(y-y.mean(0)).reshape(len(y),64))
        dirs=[]
        for w in np.split(L,8,axis=1):dirs.append(np.linalg.eigh(w@w.T)[1][:,-1])
        dirs=np.array(dirs)
        for j in range(8):
            group={j}
            for _ in range(8):group.update(np.where((np.abs(dirs@dirs[list(group)].T)>=.8).any(1))[0])
            assert group==set(np.where(groups[k]==groups[k,j])[0])
            direction=np.linalg.svd(dirs[list(group)],full_matrices=False)[2][0]
            assert abs(vec[k,j]@direction)>1-1e-7
    out=[];messages=[]
    for k in range(5):
        train=(err if k==2 else x)@vec[k].T
        cols=(cur-past@F if k==2 else cur)@vec[k].T
        messages.append(cols);rows=[]
        for lag in range(8):
            w=solve(np.column_stack([h,train[:,lag]]),y[:,lag])
            assert np.allclose(w,model['weights'][k][lag])
            rows.append(past@w[:-1]+np.outer(cols[:,lag],w[-1]))
        out.append(np.stack(rows,1))
    out+=[(np.column_stack([past,cur])@full).reshape(-1,8,8),(past@base).reshape(-1,8,8)]
    out=np.stack(out,1)
    for key,val in [('x',cur),('h',past),('y',target),('messages',np.stack(messages,1)),('pred',out)]:assert np.allclose(q[key],val[:32])
    ref=np.flatnonzero(np.arange(len(target))%8<4);loss=((out[ref]-target[ref,None])**2).mean((0,2,3))
    rat=[];by=[]
    for subset in [np.arange(8),np.flatnonzero(kind==0),np.flatnonzero(kind==1)]:
        vals=[]
        for lag in subset:
            key=1+kind[lag];delta=target[ref^key,lag]-target[ref,lag]
            changes=[out[ref^j,:,lag]-out[ref,:,lag] for j in (key,3-key,4)]
            changes[0]-=delta[:,None]
            vals.append((np.array(changes)**2).mean((1,3))/np.mean(delta**2))
        r=np.mean(vals,0)
        if len(subset)==8:rat=r
        else:by.append(np.vstack([r,((out[ref][:,:,subset]-target[ref][:,None,subset])**2).mean((0,2,3))]))
    assert np.allclose(by,q['by']) and np.allclose(rat,q['rat']) and np.allclose(loss,q['loss'])
    assert np.allclose([np.linalg.norm(cur[ref^i]-cur[ref],axis=1).mean() for i in [1,2,4]],q['dist'])
    for k in range(7):
        ok=[k>=5 or all((kind[i]==kind[j])==(groups[k,i]==groups[k,j]) for i in range(8) for j in range(i))]
        ok.extend(rat[:,k]<=[.20,.10,.15]);ok.extend([loss[k]/loss[6]<=.95,loss[k]<=1.05*loss[5]+.005])
        assert np.array_equal(ok,np.array(q['checks'])[:,k]) and all(ok)==q['passed'][k]
for key in ['loss','rat','by','dist','passed']:
    a=np.array([r[key] for r in R]);print(key,a.mean(0).round(5))
    if key=='loss':print('sd',a.std(0,ddof=1).round(4))
