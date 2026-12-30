from pm7.integrated.r878.unit import np,standard,fit,average,labels

def describe(x,m,i):
    a=x[i]-.5;v=m[i]
    u=a*v
    c=u[:,:-1].transpose(0,2,1)@u[:,1:]
    n=v[:,:-1].astype(float).transpose(0,2,1)@v[:,1:]
    return np.c_[average(x[i],v,.5),(c/np.maximum(1,n)).reshape(len(i),144)],np.c_[v.any(1),(n>0).reshape(len(i),144)]
def questions(x,m,i):
    a=x[i];v=m[i]
    h=v[:,:-2]&v[:,2:]
    triple=(a[:,:-2]>.5)&(a[:,1:-1]>.5)&(a[:,2:]>.5)
    t=h&v[:,1:-1]
    return np.c_[average((a[:,:-2]-a[:,2:])**2,h),average(triple,t)],np.c_[h.any(1),t.any(1)]
def project(x,m,ix):
    pre=ix<24576
    a=standard(describe(x,m,ix[:,None]+np.arange(-64,0))[0],pre)
    y,z=describe(x,m,ix[pre,None]+np.arange(8))
    g,v=labels(x,m,ix[pre],8)
    bases=[]
    for r,s in [(y,z),(g[:,:12],v[:,:12]),(g,v)]:
        avg=(r*s).sum(0)/s.sum(0)
        target=(r-avg)/np.sqrt((((r-avg)**2)*s).sum(0)/s.sum(0)+1e-10)
        w=fit(a[pre],target,s,.01)[:-1]
        bases.append(w@np.linalg.svd(a[pre]@w,False)[2][:4].T)
    bases.append(np.linalg.svd(a[pre],False)[2][:4].T)
    return a,np.stack(bases)
def readers(a,basis,past,y,z,train,test):
    out=[];weights=[]
    for c in [a@p for p in basis]+[a,np.zeros((len(a),1)),past]:
        q=standard(c,train)
        w=fit(q[train],y[train],z[train],.1)
        out.append(q[test]@w[:-1]+w[-1]);weights.append(np.pad(w,((0,157-len(w)),(0,0))))
    return np.stack(out+[past[test]],1),np.stack(weights)

