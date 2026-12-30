const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const names={learned:'Learned groups',place:'True places',raw:'Separate pictures',all:'Pool everything'};
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),i=get('item').value-1,t=get('task').value,j=get("step").value,m=r[t].points[j],index=i;
 const pic=n=>'<span style="display:inline-block;text-align:center;margin:5px"><svg style="display:block;width:64px" viewBox="0 0 4 4" aria-label="Picture '+n+'">'+[...r.images[n]].map((x,k)=>'<rect x="'+k%4+'" y="'+Math.floor(k/4)+'" width="1" height="1" fill="'+(x==='1'?'#006e6a':'#e4ece8')+'"/>').join('')+'</svg>'+n+'</span>';
 const dist=v=>v.map((x,k)=>x?k+' ('+pc(x)+')':'').filter(Boolean).join(' · ');
 let s='<p>Minimum fresh penalty '+r[t].entropy.toFixed(3)+'</p><table><tr><th>Model</th><th>Groups</th><th>Training</th><th>Fresh</th><th>Excess</th></tr>',p=pic(index)+'<p>Input picture '+index+'. Expand for all predicted probabilities. True distribution · '+dist(r[t].actual[i])+'</p>';
 for(const [k,l] of Object.entries(names)){
 const a=rows.map(x=>x[t].points[j].scores[k]),v=m.scores[k],e=mean(a.map(x=>x.excess));
 s+='<tr><td>'+l+'</td>'+['groups','train','fresh'].map(q=>'<td>'+mean(a.map(x=>x[q])).toFixed(3)+'</td>').join('')+'<td>'+e.toFixed(3)+'<div style="height:6px;background:#b84425;width:'+pc(e/3)+'"></div></td></tr>';
 p+='<details><summary>'+l+' · group '+v.keys[i]+' → most likely picture '+v.output[i].indexOf(Math.max(...v.output[i]))+'</summary>'+dist(v.output[i])+'</details>';
 }
 get('stats').innerHTML=s+'</table>';get('demo').innerHTML=p;
}
for(const id of ['task','trial','item','step'])get(id).onchange=draw;
draw();
