const $=id=>document.getElementById(id),names={select:'Selected',flip:'Full',random:'Random',pool:'Pooled',current:'Current',raw:'Raw'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const list=m=>Array.from({length:9},(_,j)=>m&(1<<j)?j+1:0).filter(Boolean).join(', ')||'none';
function draw(){
let z=DATA.rows[$('seed').value],i=+$('item').value,x=z.sample[i],h=$('world').value,d=z.tasks[+h],q=+$('pair').value;
$('demo').innerHTML='<svg width="100%" viewBox="0 0 540 55">'+Array.from({length:9},(_,j)=>'<rect x="'+(j*60+3)+'" y="3" width="50" height="45" rx="6" fill="'+(x.board&(1<<j)?'#00776f':'#676973')+'"/><text x="'+(28+j*60)+'" y="32" text-anchor="middle" fill="white">'+(j+1)+'</text>').join('')+'</svg>'+table(['Task','Selected switches','Forecast','Bit','True answer','Reading'],z.oldMasks.map((m,j)=>[j+1,list(m),x.forecast[j].toFixed(3),(x.code>>j)&1,x.state[j],x.reading[j]]))+'<p>Question '+(1+Number(h))+' · '+category(d)+' · minimum error using old answers '+d.floor.toFixed(5)+'</p>'+'<p>Selected flips '+z.pairs[z.choice].map(v=>v+1).join(', ')+' · example random flips '+z.pairs[q].map(v=>v+1).join(', ')+'</p>'+table(['Switch','Forecasts','Selected','Example random'],x.raw.map((_,j)=>[j+1,squares(x.flip,j),z.pairs[z.choice].includes(j)?'Yes':'',z.pairs[q].includes(j)?'Yes':'']))+table(['Method','Input bits','Prediction','True chance','Reading'],Object.entries(names).map(([k,l])=>{let m=k==='random'?d.options[q]:d.models[k];return [l,x[k==='random'?String(q):k].join(''),m.outputs[i].toFixed(3),d.truth[i],d.reading[i]]}));
$('stats').innerHTML=['Missing detail','Sufficient','Repeat or reversal'].map(c=>{
let runs=DATA.rows.map(v=>v.tasks.filter(t=>category(t)===c)).filter(r=>r.length);
return '<h3>'+c+' · '+runs.length+' runs</h3>'+table(['Method','Minimum for input','Error','Loss'],Object.entries(names).map(([k,l])=>[l,...['floor','error','loss'].map(f=>(runs.reduce((a,r)=>a+r.reduce((b,t)=>b+t.models[k][f],0)/r.length,0)/runs.length).toFixed(5))]));
}).join('');
}
function squares(a,j){return a.slice(3*j+3,3*j+6).map(b=>'<span style="color:'+(b?'#00776f':'#bbb')+'">'+(b?'■':'□')+'</span>').join(' ')}
function category(d){return d.duplicate?'Repeat or reversal':d.floor>0?'Missing detail':'Sufficient'}
$('pair').oninput=draw;$('seed').onchange=draw;
$('world').oninput=draw;$('item').oninput=draw;draw();
