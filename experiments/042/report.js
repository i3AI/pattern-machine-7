const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names={10:'Repeated network',11:'Repeated table',40:'Direct network',41:'Direct table'};
for(const [id,v] of [['trial',rows.map(r=>r.seed)],['item',Array.from({length:9},(_,j)=>j+1)]]){
 $(id).innerHTML=v.map(x=>'<option>'+x+'</option>').join('');$(id).value=String(v[0]);
}
function draw(){
 const r=rows.find(t=>t.seed==$('trial').value),i=$('item').value-1,k=$('mode').value,m=r.models[k+$('model').value],last=m.trace[m.trace.length-1];
 const avg=(n,key)=>rows.reduce((v,t)=>v+t.models[k+n][key],0)/rows.length;
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Method</th><th>Whole picture</th><th>Agreement</th><th>Sensitivity</th><th>Reward error</th></tr>'+Object.entries(names).map(([n,l])=>'<tr><td>'+l+'</td>'+['acc','stable','single'].map(a=>'<td>'+pc(avg(n,a))+'</td>').join('')+'<td>'+avg(n,'error').toFixed(4)+'</td></tr>').join('')+'</table></div>';
 const strip=(label,v)=>'<p>'+label+'</p><svg viewBox="0 0 600 52" style="width:100%;max-width:600px">'+[0,1].map(b=>[...v[2*i+b]].map((s,j)=>'<rect x="'+(25*j+2)+'" y="'+(25*b+2)+'" width="21" height="21" fill="'+(Number(s)?'#006e6a':'#e5ece8')+'" stroke-width="3" stroke="'+(v[2*i][j]==v[2*i+1][j]?'none':'#c54a18')+'"/>').join('')).join('')+'</svg>';
 $('demo').innerHTML=strip('Input pair',r.inputs)+m.trace.map((v,j)=>strip('Predicted tick '+(m.trace.length===1?4:j+1),v)).join('')+strip('Actual fourth tick',r.targets)+'<p>Known first reward '+r.labels[i][0]+' · forecast for partner '+pc(last[2*i]===last[2*i+1]?r.labels[i][0]:.5)+' · actual '+r.labels[i][1]+'.</p>';
}
for(const id of ['trial','item','mode','model'])$(id).onchange=draw;
draw();
