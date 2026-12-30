const el=id=>document.getElementById(id);
const names={continuous:'Two decimal numbers',two:'Two bits',three:'Three bits'};
const percent=x=>(x*100).toFixed(2)+'%';
const bar=(name,v)=>'<div style="margin:12px 0"><div class="row"><span>'+name+'</span><b>'+percent(v)+'</b></div><div style="height:12px;background:#e7eeea"><div style="height:100%;width:'+100*v+'%;background:#006e6a"></div></div></div>';
let hidden=false;
function draw(){
 el('ideal').innerHTML=[1,2,3,4].map(i=>bar('Position '+(8+2*i),hidden?.25:Number(+el('move').value===i))).join('');
 el('toggle').textContent=hidden?'Restore first picture':'Hide first picture';
 el('toggle').setAttribute('aria-pressed',String(hidden));
}
function measured(){
 const s=el('seed').value,j=el('measure').selectedIndex;
 const [k,m]=[['visible','accuracy'],['visible','tv'],['masked','tv'],['masked','confidence']][j];
 el('measured').innerHTML=Object.entries(names).map(([mode,name])=>{
 const group=DATA.rows.filter(r=>r.mode===mode&&(s==='all'||+s===r.seed));
 return bar(name,group.reduce((sum,r)=>sum+r[k][m],0)/group.length);
 }).join('');
 el('target').textContent=['Higher is better. Threshold 95%.','Lower is better. Maximum 5%.','Lower is better. Maximum 10%.','Ideal value 25%.'][j];
}
function pass(r){return r.visible.accuracy>=.95&&r.visible.tv<=.05&&r.masked.tv<=.10}
el('passes').innerHTML='<table><tr><th>Message</th>'+[0,1,2,3,4].map(i=>'<th>Run '+i+'</th>').join('')+'<th>Total</th></tr>'+Object.entries(names).map(([mode,name])=>{
 const rows=DATA.rows.filter(r=>r.mode===mode);
 return '<tr><td>'+name+'</td>'+rows.map(r=>pass(r)?'<td style="background:#d5eee5">Pass</td>':'<td>Miss</td>').join('')+'<td>'+rows.filter(pass).length+'/5</td></tr>';
}).join('')+'</table>';
el('toggle').onclick=()=>{hidden=!hidden;draw()};
el('move').onchange=draw;
el('measure').onchange=el('seed').onchange=measured;
draw();measured();
