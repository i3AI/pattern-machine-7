const $=id=>document.getElementById(id),names={joint:'Joint',single:'Single',easy:'Easy',random:'Random',intended:'Intended',carry:'Carry',direct:'Direct'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const list=m=>Array.from({length:9},(_,j)=>m&(1<<j)?j+1:0).filter(Boolean).join(', ')||'none';
function draw(){
let z=DATA.rows[$('seed').value],i=+$('item').value,x=z.sample[i],h=$('world').value,d=z[h];
$('demo').innerHTML='<svg width="100%" viewBox="0 0 540 55">'+Array.from({length:9},(_,j)=>'<rect x="'+(j*60+3)+'" y="3" width="50" height="45" rx="6" fill="'+(x.board&(1<<j)?'#00776f':'#676973')+'"/><text x="'+(28+j*60)+'" y="32" text-anchor="middle" fill="white">'+(j+1)+'</text>').join('')+'</svg>'+table(['Lamp','Wiring','Learned switches','Forecast','Candidate bit','True state','Reading'],z.wiring.map((m,j)=>[j+1,list(m),list(z.learned[j]),x.forecast[j].toFixed(3),(x.code>>j)&1,x.truth[j],x.reading[j]]))+'<p>Alarm compares '+'lamps '+d.target.map(v=>v+1).join(' and ')+'.</p>'+table(['Method','Inputs','Forecast','True chance','Reading'],Object.entries(names).map(([k,l])=>{let m=d.models[k];return [l,m.selected?'Lamps '+m.selected.map(j=>j+1).join(', '):'Switches '+list(d.raw),m.outputs[i].toFixed(3),d.truth[i],d.reading[i]]}));
$('stats').innerHTML=table(['Method','Error','Loss'],Object.entries(names).map(([k,l])=>[l,...['error','loss'].map(f=>(DATA.rows.reduce((s,v)=>s+v[h].models[k][f],0)/DATA.rows.length).toFixed(5))]));
}
for(let id of ['world','seed'])$(id).onchange=draw;
$('item').oninput=draw;draw();
