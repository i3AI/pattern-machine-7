const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const names={group:'Learned group',neighbor:'Predictive neighbor',pixels:'Visual neighbor',raw:'Exact lookup',random:'Random group',ideal:'True place'};
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),i=get('item').value-1,j=get('step').value,t=get('task').value,m=r[t][j],index=r.test[i];
 const pic=n=>'<span style="display:inline-block;text-align:center;margin:5px"><svg style="display:block;width:64px" viewBox="0 0 4 4" aria-label="Picture '+n+'">'+[...r.images[n]].map((x,k)=>'<rect x="'+k%4+'" y="'+Math.floor(k/4)+'" width="1" height="1" fill="'+(x==='1'?'#006e6a':'#e4ece8')+'"/>').join('')+'</svg>'+n+'</span>';
 const dist=v=>v.map((x,k)=>x?k+' ('+pc(x)+')':'').filter(Boolean).join(' · ');
 let s='<table><tr><th>Model</th><th>Error</th><th>Correct destination</th></tr>',p='<p>Input '+index+' and its learned group, with input first</p>'+pic(index)+r.code.map((x,k)=>x===r.code[index]&&k!==index?pic(k):'').join('');
 p+='<p>Picture numbers identify patterns. Only outcomes with positive probability are listed.</p><p>A prediction · '+dist(r.source[i])+'<br>Actual A distribution · '+dist(r.target[i])+'</p><p>Actual B distribution · '+dist(m.actual[i])+'</p>';
 for(const [k,l] of Object.entries(names)){
 const a=rows.map(x=>x[t][j].scores[k]),e=mean(a.map(x=>x.error)),v=m.scores[k];
 s+='<tr><td>'+l+'</td><td>'+pc(e)+'<div style="height:6px;background:#b84425;width:'+pc(e)+'"></div></td><td>'+pc(mean(a.map(x=>x.acc)))+'</td></tr>';
 p+='<details><summary>'+l+' · lookup key '+v.input[i]+' → picture '+v.output[i].indexOf(Math.max(...v.output[i]))+'</summary>'+dist(v.output[i])+'</details>';
 }
 get('stats').innerHTML=s+'</table>';get('demo').innerHTML=p;
}
for(const id of ['task','trial','step','item'])get(id).onchange=draw;
draw();
