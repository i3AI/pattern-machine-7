from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def design(x):return np.column_stack([x,np.ones(len(x))])
def ridge(x,y):
    a=design(x)
    return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@y)
for r in rows:
    k=r['seed'];d=r['domain'];x=data(k,d)
    if not d:
        eq(x[1024:2048:2],images[k,1024:1536]/255);eq(x[1025:2048:2],images[k,1536:2048]/255)
    forecasts=np.zeros((3090,12,140));errors=[];loss=[];selected=[];samples=[]
    for t in range(64,len(x),32):
        past=x[max(0,t-512):t];L=ridge(past[:,:56],past[:,56:])
        p=np.linalg.eigh(L[:-1].T@L[:-1])[1][:,-8:]
        for a in range(1,13):
            M=ridge(past[:-a,56:]@p,past[a:,56:])
            forecasts[t+a-1:t+a+31,a-1]=np.clip(design(x[t-1:t+31,56:]@p)@M,0,1)
        if t<96:continue
        risk=np.vstack(errors[-6:]).mean(0) if errors else np.zeros(12)
        eq(risk,r['trace'][len(errors)])
        j=risk.argmin();selected.extend([j+1]*32)
        b=forecasts[t:t+32]
        local=np.clip(design(x[t:t+32,:56])@L,0,1)
        out=local[:,None]+(np.stack([b[:,j],local,b.sum(1)/12,b[:,3],b[:,7 if 1024<=t<2048 else 3],forecasts[t-1:t+31,j]],1)-local[:,None])/4
        loss.extend(np.mean((out-x[t:t+32,None,56:])**2,2))
        errors.append(np.mean((b-x[t:t+32,None,56:])**2,2))
        for e in r['samples']:
            i=e['t']
            if t<=i<t+32:
                eq(e['past'],x[i-13:i][::-1]);eq(e['bank'],b[i-t]);eq(e['out'],out[i-t]);eq(e['actual'],x[i]);eq(e['risk'],risk);assert e['chosen']==j+1
    eq(loss,r['loss']);eq(selected[::32],r['sel'])
    for a,g in enumerate(groups):
        eq(np.array(loss)[g-96].mean(0),r['cost'][a]);eq(np.mean(np.array(selected)[g-96]==lag[g]),r['accuracy'][a])
    assert [e['t'] for e in r['samples']]==[i for g in groups[:5] for i in (g[0],g[np.argmax(np.array(loss)[g-96,0]-np.array(loss)[g-96,1])])]
draws=np.random.default_rng([582,2]).integers(0,12,(50000,12))
for i in range(2):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,4]):
        diff=a-a[:,:,[ref]]
        for m in range(6):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
