const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names={gain:'Action information',predict:'Predictability',marginal:'Average difference',two:'Two readings'},bits=['Left','Right','Unequal'];
for(const [id,v] of [['trial',rows.map(r=>r.seed)],['item',[1,2,3,4,5,6]]]){
 $(id).innerHTML=v.map(x=>'<option>'+x+'</option>').join('');$(id).value=String(v[0]);
}
function draw(){
 const w=$('world').value,t=rows.find(r=>r.seed==$('trial').value)[w],i=$('item').value-1;
 const avg=(n,m)=>pc(rows.reduce((s,r)=>s+r[w].models[n][m],0)/rows.length);
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Method</th><th>Goal</th><th>Controlled forecast</th><th>Independent forecast</th></tr>'+Object.entries(names).map(([n,l])=>'<tr><td>'+l+'</td>'+['success','controlled','other'].map(k=>'<td>'+avg(n,k)+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const strip=v=>'<svg viewBox="0 0 800 52" style="width:100%">'+v.map((z,j)=>'<rect x="'+(25*j+2)+'" y="2" width="21" height="48" rx="5" fill="#dbe9e4" stroke="'+(t.loc[i]==j?'#c54a18':'none')+'" stroke-width="3"/>'+[z>>1,z%2].map((b,h)=>'<circle cx="'+(25*j+12.5)+'" cy="'+(14+24*h)+'" r="8" fill="'+(b?'#006e6a':'white')+'"/>').join('')).join('')+'</svg>';
 $('demo').innerHTML='<p>Requested bit '+t.goal[i]+' at cell '+t.loc[i]+'. Controlled reading '+bits[t.actual]+', independent reading '+bits[t.other]+'.</p>'+strip(t.inputs[i])+'<p>Reduction in prediction error from knowing the button · '+bits.map((b,j)=>b+' '+t.gain[j].toFixed(4)).join(' · ')+'</p><div class="scroll"><table><tr><th>Model</th><th>Readings</th><th>Controlled</th><th>Independent</th><th>Press?</th></tr>'+Object.entries(t.models).map(([n,m])=>'<tr><td>'+names[n]+'</td><td>'+m.select.map(j=>bits[j]).join(', ')+'</td><td>'+m.forecast[i].join(', ')+'</td><td>'+m.independent[i].join(', ')+'</td><td>'+(m.choice[i]?'Yes':'No')+'</td></tr>').join('')+'<tr><td>Truth</td><td></td><td>'+t.targets[i].join(', ')+'</td><td>'+[t.passive[i],t.passive[i]].join(', ')+'</td><td>'+(t.targets[i][1]==t.goal[i]?'Yes':'No')+'</td></tr></table></div>';
}
for(const id of ['trial','item','world'])$(id).onchange=draw;
draw();
