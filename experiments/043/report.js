const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names=['Left','Right','Unequal','Raw · most frequent','Raw · sampled','Selected'];
$('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');$('trial').value='820';
function strip(label,v,pair=false){
 return '<p>'+label+'</p><svg viewBox="0 0 600 33" style="width:100%;max-width:600px">'+v.map((x,j)=>'<rect x="'+(50*j+1)+'" y="1" width="46" height="30" rx="5" fill="#e5ece8"/>'+(pair?[x>>1,x%2]:[x]).map((b,h)=>'<circle cx="'+(50*j+(pair?14+20*h:24))+'" cy="16" r="8" fill="white"/><circle cx="'+(50*j+(pair?14+20*h:24))+'" cy="16" r="8" opacity="'+b+'" fill="#006e6a"/>').join('')).join('')+'</svg>';
}
function draw(){
 const w=$('world').value,t=rows.find(r=>r.seed==$('trial').value)[w],v=$('version').value,i=$('item').value-1,p=t.hidden;
 const bit=x=>[x>>1,x%2,(x>>1)^(x%2)][p];
 const avg=(j,k)=>pc(rows.reduce((s,r)=>s+r[w].models[j][k],0)/rows.length);
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Model</th><th>One move</th><th>Four moves</th><th>All 12 correct</th></tr>'+names.map((n,j)=>'<tr><td>'+n+'</td>'+['one','acc','exact'].map(k=>'<td>'+avg(j,k)+'</td>').join('')+'</tr>').join('')+'</table></div>';
 $('demo').innerHTML='<p>Buttons '+t.actions[i].join(' → ')+' · lamp reads '+names[p]+'. '+(t.accept?'Accepted ':'Rejected ')+names[t.selected]+'. Late errors · '+t.loss.slice(0,3).map((l,j)=>names[j]+' '+l[1].toFixed(5)).join(' · ')+'</p>'+strip('Input',t.inputs[v][i],true)+strip('Observed after four presses',t.actual[v][i],true)+strip('Correct readings',t.actual[v][i].map(bit))+t.models.map((m,j)=>strip(names[j]+' · lamp '+pc(m.examples[v][i][0]),m.examples[v][i])).join('');
}
for(const id of ['trial','version','item','world'])$(id).onchange=draw;
draw();
