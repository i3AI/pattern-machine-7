const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(1)+'%',names={direct:'Direct choice',small:'Smallest near best',relative:'Near full',shared:'Common property',full:'All inputs'},models=['Button alone','Left','Right','Unequal','Both bits'];
$('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');$('trial').value='880';
function draw(){
 const r=rows.find(t=>t.seed==$('trial').value),k=$('step').value,q=$('question').value,i=3*($('item').value-1),u=r.budgets[k];
 const avg=(n,f)=>rows.reduce((s,t)=>s+f(t.budgets[k].methods[n]),0)/rows.length;
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Strategy</th><th>Selected in this run</th><th>Mean avoidable error</th><th>A/B reversal</th></tr>'+Object.entries(names).map(([n,l])=>'<tr><td>'+l+'</td><td>'+models[u.methods[n].choice[q]]+'</td><td>'+avg(n,v=>v.excess[q]).toFixed(5)+'</td><td>'+pc(avg(n,v=>v.reversal))+'</td></tr>').join('')+'</table></div>';
 const fmt=a=>a.map(pc).join(' · ');
 $('demo').innerHTML='<p>A uses '+models[r.g+1]+'. B uses '+models[r.h+1]+'. Button '+r.inputs[i][0]+'.</p>'+['Original','A edit','B edit'].map((l,b)=>'<h4>'+l+'</h4><svg viewBox="0 0 330 50" style="width:100%;max-width:360px">'+r.inputs[i+b].slice(1).map((v,j)=>'<rect x="'+(j*110+2)+'" y="2" width="100" height="45" rx="6" fill="#e6eeea" stroke-width="3" stroke="'+(b&&j===1?'#c54a18':'none')+'"/>'+[v>>1,v%2].map((x,h)=>'<circle cx="'+(j*110+32+40*h)+'" cy="24" r="14" fill="'+(x?'#006e6a':'white')+'"/>').join('')).join('')+'</svg><p>Correct probabilities · '+fmt(r.truth[q][i+b])+'</p>'+models.map((name,j)=>'<div>'+name+' · '+fmt(u.models[q][j].example[i+b])+'</div>').join('')).join('');
}
for(const id of ['trial','item','step','question'])$(id).onchange=draw;
draw();
