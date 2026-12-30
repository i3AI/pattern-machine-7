from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def design(x):return np.column_stack([x,np.ones(len(x))])
def ridge(x,y):
    a=design(x)
    return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@y)
for k,r in enumerate(rows[:12]):
    x=source.data(k);X=x[:,:56];Y=x[:,56:];z=np.zeros((len(x),8));res=np.zeros_like(Y)
    R=np.linalg.qr(np.random.default_rng([584,k]).normal(size=(140,8)))[0]
    queue=np.zeros((len(x)+12,3,13,140));loss=[];risk=[];prev=None
    for t in range(96,len(x),32):
        L=ridge(X[:t],Y[:t]);p=np.linalg.svd(L[:-1],full_matrices=False)[2][:8].T
        if prev is not None:
            u,_,v=np.linalg.svd(p.T@prev);p=p@u@v
        prev=p
        # Use original blockwise fit for saved coordinates if numerical signs differ.
        z[t:t+32]=Y[t:t+32]@p
        l=(design(X[t:t+32])@L).clip(0,1)
        if t>=160:
            for j in range(1,13):
                a=max(96,t-j-512);b=t-j
                for m,h in enumerate([z,Y@R if j==1 else rand,Y]):
                    if m==1:rand=h
                    M=ridge(h[a:b],res[a+j:t])
                    queue[t+j-1:t+j+31,m,j]=design(h[t-1:t+31])@M
        q=queue[t:t+32];v=np.mean(risk[-6:],0) if risk else np.zeros((3,13))
        j,u,h=v.argmin(1);f=1+v[0,1:].argmin() if risk else 0
        eq([j,u,h,f],r['sel'][t//32-3])
        out=(l[:,None]+np.stack([q[:,0,j],q[:,0,0],q[:,1,u],q[:,2,h],queue[t-1:t+31,0,j],q[:,0,f]],1)).clip(0,1)
        loss.extend(np.mean((out-Y[t:t+32,None])**2,2))
        if t>=192:risk.append(np.mean(((l[:,None,None]+q).clip(0,1)-Y[t:t+32,None,None])**2,(0,3)))
        res[t:t+32]=Y[t:t+32]-l
        for e in rows[k+12*((t//1024+k)%2)]['samples']:
            i=e['t']
            if t<=i<t+32:
                eq(e['out'],out[i-t]);eq(e['actual'],x[i]);eq(e['risk'],v);eq(e['past'],x[i-13:i][::-1])
                eq(np.linalg.norm(e['codes'],axis=1),np.linalg.norm(z[i-13:i][::-1],axis=1))
    eq(loss,r['loss'])
    for d in (0,1):
        for m,g in enumerate(groups(k,d)):eq(np.array(loss)[g-96].mean(0),rows[k+d*12]['cost'][m])
draws=np.random.default_rng([584,2]).integers(0,12,(50000,12))
for i in range(2):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,1,3]):
        diff=a-a[:,:,[ref]]
        for m in range(7):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
