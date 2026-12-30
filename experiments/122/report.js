const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const names={repeat:'Repeat',direct:'Direct',full:'Full',simple:'Simple',replay:'Replay',given:'Given'},bits=x=>x.toString(2).padStart(4,'0');
function draw(){
const r=DATA.rows[$('seed').value],d=r.checks[+$('time').value],i=+$('item').value,p=[d.left[i],d.right[i]];
$('demo').innerHTML='<svg viewBox="0 0 480 60" width="100%">'+p.map((x,j)=>[...bits(x)].map((b,k)=>'<rect x="'+(15+j*255+k*50)+'" y="5" width="42" height="48" rx="5" fill="'+(+b?'#00776f':'#676973')+'"/>').join('')).join('')+'</svg>'+table(['Keys','Chance high','Sent','True tone'],p.map(x=>[bits(x),d.prob[x].toFixed(3),+(d.prob[x]>.5),r.tones[x]]))+table(['Model','Input','Chance of accent','Actual accent','Sensor'],Object.entries(names).map(([k,l])=>[l,p.map(x=>k==='given'?r.tones[x]:k==='simple'?d.majority[x]:['full','direct'].includes(k)?bits(x):+(d.prob[x]>.5)).join(' → '),d.models[k].outputs[i].toFixed(4),d.truth[i],d.heard[i]]));
}
$('stats').innerHTML=table(['Model',32,128,384,768],Object.entries(names).map(([k,l])=>[l,...DATA.rows[0].checks.map((_,i)=>(DATA.rows.reduce((s,r)=>s+r.checks[i].models[k].error,0)/DATA.rows.length).toFixed(4))]));
for(let id of ['time','seed'])$(id).onchange=draw;
$('item').oninput=draw;draw();
