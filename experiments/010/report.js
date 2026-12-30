const el=id=>document.getElementById(id), pct=x=>(100*x).toFixed(2)+'%', avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
const names={raw:'Lights',random:'Untrained activity',hidden:'Trained activity',forecasts:'Gate forecasts',truth:'Actual gates'};
function draw(){
 const rows=DATA.rows.filter(r=>r.task===el('task').value),r=rows.find(x=>x.seed==el('trial').value),i=+el('display').value-1,j=+el('step').value;
 let s='<table><tr><th>Input</th><th>Accuracy</th><th>Spread</th><th>Probability error</th></tr>',p='<p>Lights in order (● on, ○ off)</p><p style="font-size:1.4em">'+r.displays[i].map(x=>x?'●':'○').join(' ')+'</p>';
 p+=['A','B','C','D','Unused'].map((g,k)=>g+' ('+r.assignment.slice(2*k,2*k+2).map(x=>x+1).join(', ')+')').join(' · ');
 p+='<p>First network, A through D<br>'+r.source.example[i].map(pct).join(' · ')+'<br>Actual openings (1 means open) '+r.inputs.truth.values[i].join(' ')+'</p><p>Second networks · correct answer <b>'+(r.targets[i]?'yes':'no')+'</b>. Expand each row for its 32 input values.</p>';
 for(const [k,label] of Object.entries(names)){
 const a=rows.map(x=>x.history[k][j]),m=avg(a.map(x=>x.acc)),sd=Math.sqrt(a.reduce((v,x)=>v+(x.acc-m)**2,0)/(a.length-1));
 s+='<tr><td>'+label+'</td><td>'+pct(m)+'<div style="background:#006e6a;height:6px;width:'+pct(m)+'"></div></td><td>'+(sd*100).toFixed(2)+'</td><td>'+pct(avg(a.map(x=>x.error)))+'</td></tr>';
 const f=r.inputs[k],x=f.values[i].map((v,t)=>(v-f.mu[t])/f.scale[t]);
 p+='<details><summary>'+label+' → '+pct(r.history[k][j].example[i][0])+' chance of yes</summary>'+x.concat(Array(32-x.length).fill(0)).map(v=>v.toFixed(3)).join(' ')+'</details>';
 }
 el('scores').innerHTML=s+'</table>';el('pairs').innerHTML=p;
}
for(const id of ['trial','display','task','step'])el(id).onchange=draw;
draw();
