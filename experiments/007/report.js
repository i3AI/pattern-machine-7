const el=id=>document.getElementById(id);
el('run').innerHTML=DATA.rows.filter(r=>!r.control).map(r=>'<option>'+r.seed+'</option>').join('');
el('pattern').selectedIndex=1;
function draw(){
 const q=el('cart').selectedIndex,control=!!el('control').selectedIndex;
 const r=DATA.rows.find(r=>r.seed===+el('run').value&&r.control===control);
 const f=r.forecasts.find(x=>x.pattern===el('pattern').value&&x.query===q);
 el('lights').innerHTML=[...f.pattern].map((b,i)=>'<div style="padding:12px;text-align:center;flex:1;min-width:80px;border:3px solid '+(i===r.chosen[q]?'#b84425':'#edf2ef')+';color:'+(+b?'white':'#122e38')+';background:'+(+b?'#006e6a':'#edf2ef')+'">Light '+(i+1)+'<br><b>'+(+b?'ON':'OFF')+'</b></div>').join('');
 el('assignment').textContent='Cart A uses light '+(r.correct[0]+1)+'. Cart B uses light '+(r.correct[1]+1)+'. The learner chose light '+(r.chosen[q]+1)+'. '+(control?'The label no longer identifies which cart generated the answer.':'');
 const labels=['Ideal probabilities','One chosen light','Neural network','Ignore lights','Assigned light'];
 el('forecast').innerHTML='<table><tr><th>Forecast</th><th>1 space</th><th>2 spaces</th><th>3 spaces</th><th>4 spaces</th></tr>'+[f.truth,f.p[2],f.p[1],f.p[0],f.p[3]].map((v,i)=>'<tr><td>'+labels[i]+'</td>'+v.map(p=>'<td style="background:rgba(0,110,106,'+p*.5+')">'+(100*p).toFixed(2)+'%</td>').join('')+'</tr>').join('')+'</table>';
}
for(const id of ['run','cart','control','pattern'])el(id).onchange=draw;
draw();
