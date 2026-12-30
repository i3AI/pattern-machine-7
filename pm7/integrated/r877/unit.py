from pm7.integrated.r876.unit import Unit,np

def online(x,m):
    n=len(x);fast=Unit();slow=Unit();flat=Unit()
    a=np.zeros((3,24));b=a.copy();c=a.copy()
    y=np.where(m,x,0);ema=np.full(12,.5)
    f=np.empty((n,3,12));s=np.empty((n//8,3,12));p=np.empty((n,5,12))
    w=np.zeros((3,1));ws=[]
    for start in range(0,n,64):
        fa=np.empty((3,64,24));ca=fa.copy();sa=np.empty((3,8,24))
        ws.append(w)
        for k in range(8):
            i=start+k*8
            sa[:,k]=b
            h=s[i//8];h[:]=slow.predict(b);h[2]=ema
            b=np.zeros_like(b);avg=np.zeros(12)
            for j in range(i,i+8):
                fa[:,j-start]=a;ca[:,j-start]=c
                f[j]=fast.predict(a)
                z=f[j]+w*(h-f[j])
                p[j,:2]=z[:2];p[j,2]=f[j,1];p[j,3]=z[2];p[j,4]=flat.predict(c)[0]
                ema+=.1*(y[j]-m[j]*ema)
                z[1]=f[j,1]
                a[:,:12]=np.where(m[j],y[j],z)-.5
                b+=a/8
                c[:,:12]=np.where(m[j],y[j],p[j,4])-.5
                avg+=c[0,:12]/8
            c[:,12:]=avg
        z=slice(start,start+64);mask=m[z]
        fast.observe(fa,y[z],mask);flat.observe(ca,y[z],mask)
        count=mask.reshape(8,8,12).sum(1)
        slow.observe(sa,y[z].reshape(8,8,12).sum(1)/np.maximum(1,count),count>0)
        delta=(s[start//8:start//8+8].repeat(8,0)-f[z])*mask[:,None]
        w=np.clip((delta*(y[z,None]-f[z])).sum((0,2))/((delta**2).sum((0,2))+1e-9),0,1)[:,None]
    return dict(p=p,f=f,s=s,w=np.stack(ws))
