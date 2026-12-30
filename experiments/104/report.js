const $=id=>document.getElementById(id),names={repeat:'Repeat',direct:'Direct',pair:'Pair',either:'Either',mixed:'Mixed'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const list=m=>Array.from({length:9},(_,j)=>m&(1<<j)?j+1:0).filter(Boolean).join(', ')||'none';
function draw(){
let z=DATA.rows[$('seed').value],i=+$('item').value,x=z.sample[i],h=$('world').value,d=z.tasks[+h];
$('demo').innerHTML='<svg width="100%" viewBox="0 0 540 55">'+Array.from({length:9},(_,j)=>'<rect x="'+(j*60+3)+'" y="3" width="50" height="45" rx="6" fill="'+(x.board&(1<<j)?'#00776f':'#676973')+'"/><text x="'+(28+j*60)+'" y="32" text-anchor="middle" fill="white">'+(j+1)+'</text>').join('')+'</svg>'+table(['Task','Selected switches','Forecast','Bit','True answer','Reading'],z.oldMasks.map((m,j)=>[j+1,list(m),x.forecast[j].toFixed(3),(x.code>>j)&1,x.state[j],x.reading[j]]))+'<p>Question '+(1+Number(h))+' · '+category(d)+' · minimum error using old answers '+d.floor.toFixed(5)+'</p>'+table(['Method','Switches','Old forecasts','Prediction','True chance','Reading'],Object.entries(names).map(([k,l])=>{let m=d.models[k];return [l,list(m.mask&511),list(m.mask>>9),m.outputs[i].toFixed(3),d.truth[i],d.reading[i]]}));
$('stats').innerHTML=['Missing detail','Sufficient','Repeat or reversal'].map(c=>{
let runs=DATA.rows.map(v=>v.tasks.filter(t=>category(t)===c)).filter(r=>r.length);
return '<h3>'+c+' · '+runs.length+' runs</h3>'+table(['Method','Error','Loss'],Object.entries(names).map(([k,l])=>[l,...['error','loss'].map(f=>(runs.reduce((a,r)=>a+r.reduce((b,t)=>b+t.models[k][f],0)/r.length,0)/runs.length).toFixed(5))]));
}).join('');
}
function category(d){return d.duplicate?'Repeat or reversal':d.floor>0?'Missing detail':'Sufficient'}
$('seed').onchange=draw;
$('world').oninput=draw;$('item').oninput=draw;draw();
