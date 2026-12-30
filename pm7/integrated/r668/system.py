from pm7.integrated.r667.system import Network

def start(k,w):
    return [Network(k+100,w,i) for i in (0,0,0,0,4,2)]

def switch(units,k,w):
    for i in (1,2,3):
        old=units[i];new=Network(k+100,w,0)
        if i==2:new.sender.w=old.sender.w.copy()
        if i==3:new.fast,new.slow,new.probe=old.fast,old.slow,old.probe
        units[i]=new
