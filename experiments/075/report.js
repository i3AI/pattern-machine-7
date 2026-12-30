const $=id=>document.getElementById(id),rows=DATA.rows;
const names={greedy:'Repeated',first:'First only',direct:'Joint search',ordinary:'Three ticks',raw:'Eight ticks',outer:'Given first, eight events',given:'Given both'};
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('trial').value='0';
const word=n=>n?n.toString(2).slice(1):'—';
function draw(){
 const data=rows.map(r=>r[$('world').value]),w=data[$('trial').value],i=$('item').value-1,r=w.examples[i];
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 function strip(v,l){const n=Math.min(v.length,64);return '<p>'+l+'</p><svg style="width:100%" viewBox="0 0 768 '+24*Math.ceil(v.length/n)+'">'+v.map((b,h)=>'<rect x="'+(h%n)*768/n+'" y="'+24*Math.floor(h/n)+'" width="'+(768/n-1)+'" height="22" fill="'+(b?'#007973':'#dfe7e6')+'"><title>'+b+'</title></rect>').join('')+'</svg>'}
 $('demo').innerHTML=strip(r.input,'Last 192 ticks')+strip(r.outer,'Recent outcomes after '+word(w.key[0]))+strip(r.inner,'Recent outcomes after '+word(w.key[1])+' in the second row')+'<p>Tick '+r.t+' · true chance on '+(r.truth*100).toFixed(0)+'% · observed bit '+r.actual+'</p>'+table(['Method','First ending','Second ending','Forecast on'],Object.entries(names).map(([k,l])=>[l,...w.models[k].path.map(word),(w.models[k].samples[i]*100).toFixed(2)+'%']));
 $('stats').innerHTML=table(['Method','Exact','Whole stream','Nested error'],Object.entries(names).map(([k,l])=>[l,data.reduce((s,t)=>s+t.models[k].exact,0),...['error','distance'].map(f=>(data.reduce((s,t)=>s+t.models[k][f],0)/data.length).toFixed(6))]));
}
for(const k of ['trial','item','world'])$(k).onchange=draw;
draw();
