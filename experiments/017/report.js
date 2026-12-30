const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const names={twice:'Group twice',flat:'B then A',first:'A only',raw:'B only',ideal:'True regions'};
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),i=get('item').value-1,j=get('step').value,t=get('task').value,m=r.history[j],index=r.test[i];
 const pic=n=>'<span style="display:inline-block;text-align:center;margin:5px"><svg style="display:block;width:64px" viewBox="0 0 4 4" aria-label="Picture '+n+'">'+[...r.images[n]].map((x,k)=>'<rect x="'+k%4+'" y="'+Math.floor(k/4)+'" width="1" height="1" fill="'+(x==='1'?'#006e6a':'#e4ece8')+'"/>').join('')+'</svg>'+n+'</span>';
 const dist=v=>v.map((x,k)=>x?k+' ('+pc(x)+')':'').filter(Boolean).join(' · ');
 let s='<table><tr><th>Model</th><th>Groups</th><th>Error</th><th>Hit</th></tr>',p='<p>Input '+index+' and other pictures sharing its first code '+r.code[index]+'</p>'+pic(index)+r.code.map((x,k)=>x===r.code[index]&&k!==index?pic(k):'').join('');
 p+='<p>Picture '+index+' → first code '+r.code[index]+' → second code '+m.scores.twice.keys[i]+'. Expand for probabilities. Omitted outcomes have zero probability.</p>';
 function pair(label,out,truth){return '<details><summary>'+label+'</summary><p>Predicted · '+dist(out)+'</p><p>Actual · '+dist(truth)+'</p></details>'}
 p+=pair('A from picture '+index,r.a[i],r.atrue[i])+pair('B from picture '+index,m.b[i],m.btrue[i])+pair('B from code '+r.code[index]+' · outcomes are codes',m.upper[i],m.upperTrue[i])+pair('B then A from picture '+index,m.flat[i],m.flatTrue[i]);
 for(const [k,l] of Object.entries(names)){
 const a=rows.map(x=>x.history[j].scores[k]),e=mean(a.map(x=>x[t].error)),v=m.scores[k];
 s+='<tr><td>'+l+'</td><td>'+mean(a.map(x=>x.groups)).toFixed(2)+'</td><td>'+pc(e)+'<div style="height:6px;background:#b84425;width:'+pc(e)+'"></div></td><td>'+pc(mean(a.map(x=>x[t].acc)))+'</td></tr>';
 p+=pair('C · '+l+' · key '+v.keys[i],v[t].output[i],v[t].actual[i]);
 }
 get('stats').innerHTML=s+'</table>';get('demo').innerHTML=p;
}
for(const id of ['task','trial','step','item'])get(id).onchange=draw;
draw();
