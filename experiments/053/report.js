const $=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(1)+'%',names={keep:'Keep counts',reset:'Reset',saved:'Freeze counts',direct:'Joint search',informed:'Given readings'},bits=['left','right','unequal'];
for(const [id,v] of [['trial',rows.map(r=>r.seed)],['item',rows[0].aligned.examples.map(e=>e.step)]]){
 $(id).innerHTML=v.map(x=>'<option>'+x+'</option>').join('');$(id).value=String(v[0]);
}
$('item').value='143';
function strip(label,v,n){
 return '<p>'+label+'</p><svg viewBox="0 0 800 '+(n*20+4)+'" style="width:100%">'+v.map((x,j)=>'<rect x="'+(25*j+1)+'" y="1" width="23" height="'+(20*n+2)+'" rx="4" fill="#e5ece8"/>'+Array.from({length:n},(_,b)=>'<circle cx="'+(25*j+12.5)+'" cy="'+(12+20*b)+'" r="8" fill="white"/><circle cx="'+(25*j+12.5)+'" cy="'+(12+20*b)+'" r="8" opacity="'+(n==1?x:(x>>(n-b-1))%2)+'" fill="#006e6a"/>').join('')).join('')+'</svg>';
}
function draw(){
 const w=$('world').value,r=rows.find(t=>t.seed==$('trial').value)[w],x=r.examples.find(e=>e.step==$('item').value);
 const avg=(n,k,j=0)=>rows.reduce((s,t)=>s+t[w].stats[n][k][j],0)/rows.length;
 $('stats').innerHTML='<div class="scroll"><table><tr><th>Model</th><th>Early</th><th>Late</th><th>Both readings correct late</th></tr>'+Object.entries(names).map(([n,l])=>'<tr><td>'+l+'</td><td>'+avg(n,'early').toFixed(5)+'</td><td>'+avg(n,'late').toFixed(5)+'</td><td>'+pc(avg(n,'late',1))+'</td></tr>').join('')+'</table></div>';
 const label=j=>bits[Math.floor(j/3)]+' then '+bits[j%3];
 $('demo').innerHTML='<p>Button '+x.a+' · correct reading '+label(x.choice.informed)+'.</p>'+strip('Observed lights',x.x,4)+strip('Chosen intermediate pair',x.middle,2)+strip('True intermediate pair',x.first,2)+strip('Selected input to the transition table',x.codes.keep,1)+strip('True current signal',x.signal,1)+Object.entries(names).map(([n,l])=>strip(l+' · '+label(x.choice[n]),x.pred[n],1)).join('')+strip('True next signal',x.actual,1);
}
for(const id of ['trial','item','world'])$(id).onchange=draw;
draw();
