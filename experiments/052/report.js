const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(1)+'%',names={preserve:'Preserve',erase:'Erase',rolling:'Last four',reset:'Reset',reuse:'One decision'},bits=['Left','Right','Unequal','Reversed left','Reversed right','Reversed unequal'];
for(const [id,v] of [['trial',rows.map(r=>r.seed)],['item',rows[0].stable.examples.map(e=>e.step)]]){
 $(id).innerHTML=v.map(x=>'<option>'+x+'</option>').join('');$(id).value=String(v[0]);
}
$('item').value='257';
function draw(){
 const w=$('world').value,r=rows.find(t=>t.seed==$('trial').value)[w],x=r.examples.find(e=>e.step==$('item').value),i=Number($('cell').value);
 const avg=(n,k)=> (rows.reduce((s,t)=>s+t[w].metrics[n][k][0],0)/rows.length).toFixed(5);
 $('chart').innerHTML='<p>Selected run · <strong style="color:#006e6a">preserve</strong> and <strong style="color:#b84425">erase</strong>. Vertical lines mark the switches. Error scale 0 to 0.5.</p><svg viewBox="0 0 800 200" style="width:100%"><path d="M15 5V175H783M269 5V175M525 5V175" stroke="#91a9a6" fill="none"/>'+['erase','preserve'].map((n,b)=>'<polyline fill="none" stroke="'+(b?'#006e6a':'#b84425')+'" stroke-width="2" points="'+r.metrics[n].trace.map((v,j)=>(15+j*2)+','+(175-v*340)).join(' ')+'"/>').join('')+'<text x="15" y="195">0</text><text x="255" y="195">128</text><text x="510" y="195">256</text><text x="738" y="195">384</text></svg>';
 $('stats').innerHTML='<div class="scroll"><table><tr><th>All runs</th><th>First change</th><th>Second change</th><th>Late error</th></tr>'+Object.entries(names).map(([n,l])=>'<tr><td>'+l+'</td><td>'+[2,4].map(b=>(rows.reduce((s,t)=>s+t[w].metrics[n].windows[b][0],0)/rows.length).toFixed(5)).join('</td><td>')+'</td><td>'+avg(n,'late')+'</td></tr>').join('')+'</table></div>';
 const strip=v=>'<svg viewBox="0 0 800 52" style="width:100%">'+v.map((z,j)=>'<rect x="'+(25*j+2)+'" y="2" width="21" height="48" rx="5" fill="#dbe9e4" stroke="'+(i==j?'#c54a18':'none')+'" stroke-width="3"/>'+[z>>1,z%2].map((b,h)=>'<circle cx="'+(25*j+12.5)+'" cy="'+(14+24*h)+'" r="8" fill="'+(b?'#006e6a':'white')+'"/>').join('')).join('')+'</svg>';
 const tr=(l,p)=>'<tr><td>'+l+'</td>'+p.map(v=>'<td>'+pc(v)+'</td>').join('')+'</tr>';
 $('demo').innerHTML='<p>Weights for reset, last four, saved and saved reversed · '+x.weights.map(pc).join(', ')+'</p>'+'<p>Button '+x.a+' · learner reads '+bits[x.choice]+' · true reading '+bits[x.j]+' → '+bits[x.k]+'.</p><p>Input</p>'+strip(x.x)+'<p>Next display · selected pair '+x.y[i].toString(2).padStart(2,'0')+'</p>'+strip(x.y)+'<div class="scroll"><table><tr><th>Model</th><th>00</th><th>01</th><th>10</th><th>11</th></tr>'+tr('True chances',x.truth[i])+tr('Saved',x.candidates[2][i])+tr('Saved reversed',x.candidates[3][i])+Object.entries(names).map(([n,l])=>tr(l,x.pred[n][i])).join('')+'</table></div>';
}
for(const id of ['trial','item','world','cell'])$(id).onchange=draw;
draw();
