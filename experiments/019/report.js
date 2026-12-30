const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const names={lifeRegion:'Lifetime region',lifePlace:'Lifetime place',region:'Recent region',place:'Recent place',cumulative:'Cumulative choice',recent:'Recent choice',mix:'Equal mixture'};
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),j=+get('phase').value,i=5*j+(+get('item').value),t=get('task').value,period=get('period').value,m=r[t].examples[i],index=m.picture;
 const pic=n=>'<span style="display:inline-block;text-align:center;margin:5px"><svg style="display:block;width:64px" viewBox="0 0 4 4" aria-label="Picture '+n+'">'+[...r.images[n]].map((x,k)=>'<rect x="'+k%4+'" y="'+Math.floor(k/4)+'" width="1" height="1" fill="'+(x==='1'?'#006e6a':'#e4ece8')+'"/>').join('')+'</svg>'+n+'</span>';
 const dist=v=>v.map((x,k)=>x?k+' ('+pc(x)+')':'').filter(Boolean).join(' · ');
 let s='<table><tr><th>Model</th><th>Accuracy</th><th>Probability error</th><th>Penalty</th><th>Recovery</th></tr>',p=pic(index)+'<p>Trial '+(m.t+1)+' · place code '+m.keys[1]+' · region code '+m.keys[0]+'. True chance of light '+pc(m.truth)+'. Observed <b>'+(m.actual?'on':'off')+'</b>.</p>';
 function pair(label,out,truth){return '<details><summary>'+label+'</summary><p>Predicted · '+dist(out)+'</p><p>Actual · '+dist(truth)+'</p></details>'}
 p+=pair('A from picture '+index,r.a[i],r.atrue[i])+pair('B from place code '+m.keys[1],r.b[i],r.btrue[i]);
 Object.entries(names).forEach(([k,label],u)=>{
 const a=rows.map(x=>x[t].metrics[k].phases[j]),e=mean(a.map(x=>x[period].acc));
 s+='<tr><td>'+label+'</td><td>'+pc(e)+'<div style="height:6px;background:#006e6a;width:'+pc(e)+'"></div></td><td>'+pc(mean(a.map(x=>x[period].error)))+'</td><td>'+mean(a.map(x=>x[period].loss)).toFixed(3)+'</td><td>'+mean(a.map(x=>x.recovery)).toFixed(1)+'</td></tr>';
 p+='<p>'+label+' · '+(u===6?'both codes':(u<4?u%2:m.choices[u-4])?'place':'region')+' → '+pc(m.output[u])+' chance of on</p>';
 });
 get('stats').innerHTML=s+'</table>';get('demo').innerHTML=p;
}
for(const id of ['task','trial','phase','period','item'])get(id).onchange=draw;
draw();
