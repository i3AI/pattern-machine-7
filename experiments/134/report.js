const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('key',Array.from({length:16},(_,i)=>i));$('item').value='0';
const names={repeat:'Repeat',counts:'Counts',additive:'Additive',static:'Static',given:'Given',direct:'Direct'};
const color=v=>'hsl('+(v*137%360)+',62%,'+(35+15*(v%3))+'%)';
function draw(){
let r=DATA.rows[$('seed').value],live=$('family').value==='live',d=live?r.examples[+$('frame').value]:r;
$('item').max=live?63:31;
let i=Math.min(+$('item').value,live?63:31),j=+$('key').value,f=r.frames[d.step||0],q=live?[f[(i+63)%64],f[i],f[(i+1)%64]]:r.test[i],list=[['truth','Truth'],...Object.entries(names)],top=live?[f,r.frames[d.step+1]]:[q],scale=30/Math.max(...list.flatMap(([k])=>k==='truth'?d.truth[i]:d.outputs[k][i]));
$('demo').innerHTML='<svg viewBox="0 0 640 75" width="100%">'+top.map((arr,y)=>arr.map((x,z)=>'<rect x="'+z*640/arr.length+'" y="'+(y*35+2)+'" width="'+640/arr.length+'" height="31" fill="'+color(x)+'" stroke="'+(z===(live?i:1)?'black':'none')+'" stroke-width="3"/>').join('')).join('')+'</svg><p>Colors '+q.join(' → ')+' · true classes '+q.map(x=>r.classes[x]).join('')+(live?' · next center color '+r.frames[d.step+1][i]:' · '+r.size+' unseen neighborhoods')+'.</p><svg viewBox="0 0 620 252" width="100%">'+list.map(([k,l],y)=>'<text x="0" y="'+(y*36+24)+'">'+l+'</text>'+(k==='truth'?d.truth[i]:d.outputs[k][i]).map((v,x)=>'<rect x="'+(125+x*30)+'" y="'+(y*36+33-v*scale)+'" width="26" height="'+v*scale+'" fill="'+color(x)+'" stroke="'+(x===j?'black':'none')+'"/>').join('')).join('')+'</svg>'+table(['Method','Input','Upper group','Chance of '+j,'True chance'],Object.entries(names).map(([k,l])=>{let z=d.inputs[k]||d.inputs.repeat;return [l,k==='direct'?q.join(' '):z[i].toString(2).padStart(3,'0'),d.labels[k]?d.labels[k][z[i]]:'—',d.outputs[k][i][j].toFixed(4),d.truth[i][j].toFixed(4)]}));
}
$('stats').innerHTML=table(['Method','Live','Unseen'],Object.entries(names).map(([k,l])=>[l,...['live','tv'].map(w=>(DATA.rows.reduce((s,x)=>s+x[w][k],0)/DATA.rows.length).toFixed(5))]));
for(let id of ['family','seed','key','frame'])$(id).onchange=draw;
$('item').oninput=draw;draw();
