const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const names={select:'Selected',3:'Fixed three',4:'Fixed four',counts:'Counts',informed:'Informed',flat:'Flat',given:'Given'};
function draw(){
const r=DATA.rows[$('seed').value][$('family').value],n=$('family').value==='three'?3:4,d=r.checks[+$('time').value];
$('item').max=r.trials.length-1;let i=Math.min(+$('item').value,r.trials.length-1),keys=r.trials[i],tr=keys.map(x=>r.classes[x]),pred=keys.map(x=>d.code[x]);
$('demo').innerHTML='<svg viewBox="0 0 540 125" width="100%">'+[keys,pred,tr].map((row,j)=>'<text x="0" y="'+(j*40+25)+'">'+['Keys','Learned','True'][j]+'</text>'+row.map((x,k)=>'<g transform="translate('+(90+k*55)+','+(j*40)+')"><rect width="50" height="35" rx="4" fill="'+(j===0?'#384155':x?'#00776f':'#676973')+'"/><text x="25" y="23" fill="white" text-anchor="middle">'+x+'</text></g>').join('')).join('')+'</svg><p>Selected '+d.choice+' beats. Accumulated surprise in bits for three and four beats respectively was '+d.loss.map(x=>x.toFixed(1)).join(' and ')+'. Lower wins.</p>'+table(['Key pair','Drum chance','True drum'],keys.slice(1).map((x,j)=>[keys[j]+' → '+x,d.lower[keys[j]][x].toFixed(3),tr[j]^tr[j+1]]))+table(['Method','Input','Family pair','Bell chance','True bell'],Object.entries(names).map(([k,l])=>{let w=k==='select'?d.choice:+k||n,v=k==='given'?tr:pred,a=[v.slice(-2*w,-w).join(''),v.slice(-w).join('')],g=d.groups[k==='given'?k:w];return [l,k==='flat'?v.join(''):a.join(' → '),['flat','counts'].includes(k)?'—':a.map(x=>g[parseInt(x,2)]).join(' → '),d.models[k].outputs[i].toFixed(4),r.truth[i]]}));
$('stats').innerHTML=table(['Model',128,512,'Live'],Object.entries(names).map(([k,l])=>[l,...[0,1,2].map(j=>(DATA.rows.reduce((s,x)=>{let y=x[$('family').value];return s+(j===2?y.stream[k]:y.checks[j].models[k].error)},0)/DATA.rows.length).toFixed(4))]));
}
for(let id of ['time','family','seed'])$(id).onchange=draw;
$('item').oninput=draw;draw();
