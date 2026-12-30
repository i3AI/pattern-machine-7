const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('lamp',Array.from({length:12},(_,i)=>i));$('item').value='0';
const names={balanced:'Balanced',weighted:'Weighted',true:'True map'},methods={consistentOnly:'Consistency',uniform:'Uniform',surpriseOnly:'Surprise'},pair=x=>[Math.floor(x/24),x%24];
function draw(){
let r=DATA.rows[$('seed').value],n=$('world').value,d=r[n],v=d[$('method').value],i=+$('item').value,j=+$('lamp').value,q=pair(r.test[i]);
$('demo').innerHTML='<svg viewBox="0 0 528 266" width="100%">'+v.n.map((x,k)=>'<rect x="'+(k%24*22+2)+'" y="'+(Math.floor(k/24)*22+2)+'" width="18" height="18" rx="2" fill="'+(x===76?'#08766b':x===7?'#4778aa':'#c6cad1')+'" stroke="'+(r.rare[k]?'#111':'none')+'" stroke-width="3"/>').join('')+'</svg>'+table(['Practice pair','First lamps','Trials'],r.allowed.map((x,k)=>[pair(x).join(' → '),d.pilot[k].join(', '),v.n[k]]).filter((_,k)=>r.rare[k]))+'<p>Test colors '+q.join(' → ')+'. Original types '+q.map(x=>r.classes[x]).join(' → ')+'.</p>'+table(['Method','Input groups','Output group','Chance of '+j,'True chance'],Object.entries(names).map(([k,l])=>{let m=v.models[k],g=q.map(x=>m.g[x]);return [l,g.join(' → '),m.u[g[0]*Math.sqrt(m.u.length)+g[1]],m.outputs[i][j].toFixed(4),d.truth[i][j].toFixed(4)]}))+'<details><summary>All lamp probabilities</summary>'+table(['Method',...Array.from({length:12},(_,k)=>k)],[['True',...d.truth[i].map(x=>x.toFixed(3))],...Object.entries(names).map(([k,l])=>[l,...v.models[k].outputs[i].map(x=>x.toFixed(3))])])+'</details>';
$('stats').innerHTML=table(['Sampling','Map','Overall','Special','Recovery'],Object.entries(methods).flatMap(([a,b])=>Object.entries(names).map(([k,l])=>{let rows=DATA.rows.map(x=>x[n][a].models[k]);return [b,l,(rows.reduce((s,m)=>s+m.tv,0)/rows.length).toFixed(4),(rows.reduce((s,m)=>s+m.rare[0]+m.rare[1],0)/(2*rows.length)).toFixed(4),rows.filter(x=>x.correct).length+' / 20']})));
}
for(let id of ['world','lamp','seed','method'])$(id).onchange=draw;
$('item').oninput=draw;draw();
