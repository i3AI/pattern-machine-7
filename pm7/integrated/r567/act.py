import numpy as np
def act(r,t,state,target,menu,queue,used,h,policy,y):
    if policy=='Idle':return 0,0,.9**8*state,np.zeros(8)
    if policy=='Ideal':p=y
    elif policy=='Direct':p=r.D/(1.1+r.d)
    else:p=(r.A/(1.1+r.a))@r.B[0]
    base=.9**8*state
    if policy!='Blind':
        for j,(i,s) in enumerate(queue):base+=.9**(7-j)*s*p[i]
    u=p[menu]
    q=u@(target-base)
    cost=(u*u).sum(1)-2*abs(q)
    j=cost.argmin();s=1 if q[j]>=0 else -1
    if h>=0:
        if policy=='Survey' and h<len(menu):j=h;s=1
        if policy in ['Budget','Blind','Direct'] and h%4==0 and not used.all():
            j=(~used).argmax();s=1
    return int(menu[j]),s,base,s*u[j]

