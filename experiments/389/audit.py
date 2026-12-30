"""Exploratory only. Supply the geometric orientation to diagnose sign changes."""
import run,numpy as np,json
original=run.Unit.observe
def capture(self,x,y,*args):
    global ticks
    if len(self.w)==2:
        j=ticks%8;ticks+=1
        dot=self.aligned[:,0]@np.array([0,1,-1,0])/np.sqrt(2)
        angles[j].append(dot)
        a,b,g,p=original(self,x,y,*args)
        return a*(-1 if dot<0 else 1),b,g,p
    return original(self,x,y,*args)
run.Unit.observe=capture
rows=[]
for r in json.load(open(run.here/'results.json')):
    angles=[[] for _ in range(8)];ticks=0
    res=run.run(r['seed'])
    w=np.array(angles)
    rows.append([r['score'][1][0],res['score'][1,0],np.abs(w[:,128:]).mean(),(np.diff(np.sign(w[:,128:]))!=0).sum(),(np.diff(np.sign(w[:,1:]))!=0).sum()])
print(np.array(rows).round(4))
print(np.mean(rows,0))
