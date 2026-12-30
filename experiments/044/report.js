const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',names={first:'Keep two bits',second:'Reduce twice',flat:'Direct search',raw:'Four lights'},bits=['Left','Right','Unequal'];
$('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');$('trial').value='840';
function strip(label,v,n){
 return '<p>'+label+'</p><svg viewBox="0 0 600 '+(n*18+4)+'" style="width:100%;max-width:600px">'+v.map((x,j)=>'<rect x="'+(50*j+1)+'" y="1" width="46" height="'+(18*n+2)+'" rx="5" fill="#e5ece8"/>'+Array.from({length:n},(_,b)=>'<circle cx="'+(50*j+24)+'" cy="'+(11+18*b)+'" r="7" fill="'+((x>>(n-b-1))%2?'#006e6a':'white')+'"/>').join('')).join('')+'</svg>';
}
function draw(){
 const w=$('world').value,t=rows.find(r=>r.seed==$('trial').value)[w],v=w=='both'?Number($('lamp').value):0,i=$('item').value-1;
 const avg=(j,k)=>pc(rows.reduce((s,r)=>s+r[w].models[j].scores[v][k],0)/rows.length);
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Method</th><th>Selected lamp</th><th>All 12 readings</th></tr>'+Object.entries(names).map(([j,n])=>'<tr><td>'+n+'</td><td>'+avg(j,'acc')+'</td><td>'+avg(j,'exact')+'</td></tr>').join('')+'</table></div>';
 const m=t.models;
 $('demo').innerHTML='<p>Buttons '+t.actions[i].join(' → ')+' · lamp '+(v?'B':'A')+' reads '+bits[v?t.k:t.g]+'. First choice '+bits[m.first.choice]+'. Second choice '+bits[m.second.choice]+'. Accepted at the second stage · '+(m.second.passed.map(j=>bits[j]).join(', ')||'none')+'.</p>'+strip('Initial lights',t.inputs[i],4)+strip('True final two-bit state',t.actual[i],2)+strip('Correct readings',t.targets[v][i],1)+Object.entries(names).map(([j,l])=>strip(l+' · input',m[j].initial[i],{first:2,second:1,flat:1,raw:4}[j])+strip('Forecast · '+m[j].scores[v].example[i][0],m[j].scores[v].example[i],1)).join('');
}
for(const id of ['trial','item','lamp','world'])$(id).onchange=draw;
draw();
