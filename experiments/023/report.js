const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const names={individual:'Individual weight',protected:'Level weight',uniform:'Slow',full:'Full',erase:'Erase early memory'};
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),j=+get('step').value,i=+get('item').value,t=get('task').value,m=r[t].examples[i],index=m.picture,keys=r[t].metrics.protected.examples[i].keys;
 const pic=n=>'<span style="display:inline-block;text-align:center;margin:5px"><svg style="display:block;width:64px" viewBox="0 0 4 4" aria-label="Picture '+n+'">'+[...r.images[n]].map((x,k)=>'<rect x="'+k%4+'" y="'+Math.floor(k/4)+'" width="1" height="1" fill="'+(x==='1'?'#006e6a':'#e4ece8')+'"/>').join('')+'</svg>'+n+'</span>';
 const dist=v=>v.map((x,k)=>x?k+' ('+pc(x)+')':'').filter(Boolean).join(' · ');
 let s='<table><tr><th>Model</th><th>Accuracy</th><th>Probability error</th><th>Penalty</th><th>Lasting updates</th></tr>',p=pic(index)+'<p>Trial '+(m.t+1)+' · place code '+keys[1]+' · region code '+keys[0]+'. True chance of light '+pc(m.truth)+'. Observed <b>'+(m.actual?'on':'off')+'</b>.</p>';
 function pair(label,out,truth){return '<details><summary>'+label+'</summary><p>Predicted · '+dist(out)+'</p><p>Actual · '+dist(truth)+'</p></details>'}
 p+=pair('A from picture '+index,r.a[i],r.atrue[i])+pair('B from place code '+keys[1],r.b[i],r.btrue[i]);
 for(const [k,label] of Object.entries(names)){
 const a=rows.map(x=>x[t].metrics[k].history[j]),e=mean(a.map(x=>x.error)),v=r[t].metrics[k].examples[i];
 s+='<tr><td>'+label+'</td><td>'+pc(mean(a.map(x=>x.acc)))+'</td><td>'+pc(e)+'<div style="height:6px;background:#b84425;width:'+pc(e)+'"></div></td><td>'+mean(a.map(x=>x.loss)).toFixed(3)+'</td><td>'+mean(rows.map(z=>z[t].metrics[k].mass.reduce((u,v)=>u+v,0))).toFixed(1)+'</td></tr>';
 p+='<details><summary>'+label+' → '+pc(v.output)+' chance of on</summary>'+v.forecasts.map((q,h)=>'<p>'+['Fast region','Fast place','Lasting region','Lasting place'][h]+' · prediction '+pc(q)+' · weight '+pc(v.weights[h])+'</p>').join('')+'</details>';
 }
 get('stats').innerHTML=s+'</table>';get('demo').innerHTML=p;
}
for(const id of ['task','trial','step','item'])get(id).onchange=draw;
draw();
