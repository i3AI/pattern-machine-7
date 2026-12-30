from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-6)
ids=np.ravel(meta['indices']);assert len(set(ids))==len(ids)==12*3072
for j in [524,525]:
    assert not np.intersect1d(ids,json.loads((here.parent/str(j)/'digits.txt').read_text())['indices']).size
def bias(x):return np.column_stack([x,np.ones(len(x))])
def ridge(X,Y):return np.linalg.solve(X.T@X+1.1*np.eye(X.shape[1]),X.T@Y)
for row in rows:
    k=row['seed'];w=row['height']*14
    y,cycle=schedule(k);x=images[k]/255
    eq(meta['labels'][k],y)
    expected=np.roll(cycle,-1)[np.argsort(cycle)[y[1020:-4]]]
    ok=expected==y[1024:]
    forecast=np.zeros((len(x)+4,196));G=np.zeros((2,4,4));H=np.zeros((2,4))
    weights=[];loss=[]
    codes=np.zeros((len(x)+4,8))
    for t in range(64,len(y),32):
        l=max(0,t-512);B=x[l:t];v=x[t:t+32,:w]
        L=ridge(bias(B[:,:w]),B[:,w:])
        P=np.linalg.eigh(L[:-1].T@L[:-1])[1][:,-8:]
        F=ridge(bias(B[:-4,w:]@P),B[4:])
        orig=x[t-1:t+31,w:]@P
        forecast[t+3:t+35]=np.clip(bias(orig)@F,0,1)
        codes[t+3:t+35]=orig
        local=np.clip(bias(v)@L,0,1)
        estimates=[];mix=[];co=[]
        for j in [0,1]:
            p=forecast[t-j:t+32-j];a=p[:,:w];delta=p[:,w:]-local
            feats=np.c_[np.ones(len(v)),np.square(v-a).mean(1)*10,np.sum(a*v,1)/np.maximum(np.sqrt((a*a).sum(1)*(v*v).sum(1)),1e-12),np.square(delta).mean(1)*10]
            th=np.linalg.solve(G[j]+1.1*np.eye(4),H[j]);wt=np.clip(feats@th,0,1)
            estimates.append(local+wt[:,None]*delta);mix.append(wt);co.append(th)
            if t>=96:
                M=(feats[:,None,:]*delta[:,:,None]).reshape(-1,4)
                G[j]+=M.T@M;H[j]+=M.T@(x[t:t+32,w:]-local).ravel()
        if t<1024:continue
        direct=ridge(bias(np.c_[B[4:,:w],B[:-4]]),B[4:,w:])
        alt=(bias(np.c_[v,x[t-4:t+28]])@direct).clip(0,1)
        prior=forecast[t:t+32];a=prior[:,w:]
        out=np.stack([estimates[0],local,a,.5*(a+local),estimates[1],x[t-1:t+31,w:],alt,x[t:t+32,w:]],1)
        C=ridge(bias(x[:t]),np.eye(10)[y[:t]])
        combined=np.concatenate([np.tile(v[:,None],(1,8,1)),out],2)
        score=(bias(combined.reshape(-1,196))@C).reshape(32,8,10)
        loss.extend(np.stack([np.mean((out-x[t:t+32,None,w:])**2,2),score.argmax(2)!=y[t:t+32,None]],1))
        weights.extend(np.array(mix).T)
        for e in row['samples']:
            b=e['t'];i=b-t
            if 0<=i<32:
                eq(np.linalg.norm(codes[b]),np.linalg.norm(e['code']))
                for key,value in dict(actual=x[b],old=x[b-4],previous=x[b-1],prior=prior[i],shift=forecast[b-1],weights=np.array(mix)[:,i],theta=co,out=out[i],scores=score[i],label=y[b],expected=expected[b-1024]).items():eq(e[key],value)
    eq(loss,row['loss'])
    for j,g in enumerate([np.ones_like(ok),ok,~ok]):
        eq(g.sum(),row['counts'][j]);eq(np.mean(np.array(weights)[g],0),row['weights'][j]);eq(np.mean(np.array(loss)[g],0),row['cost'][2*j:2*j+2])
    assert row['win']==[row['cost'][i][0]<row['cost'][i][1] for i in (0,1)]
    if k==0:
        def at(x,y):
            return next(v for v in evaluate(x,y,w) if v[0]==1024)
        original=at(x,y)
        alt=x.copy();alt[1024:,w:]=1-alt[1024:,w:];alt[1025:]=0
        shifted=at(alt,np.where(np.arange(len(y))>=1024,0,y))
        for j in [1,2]:eq(original[j][0,:7],shifted[j][0,:7])
        for j in [3,4,5]:eq(original[j][0],shifted[j][0])
draw=np.random.default_rng([581,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]]);eq(a.mean(0),o['cost'])
    for h,j in enumerate([0,1,3,6,7]):
        d=a-a[:,:,j,None];lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('Checked disjoint data, all dense fits, hidden scores, examples, late updates, causal masking and summaries')
