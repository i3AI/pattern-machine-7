const $=id=>document.getElementById(id),names={repeat:'Two stages',mixed:'Rollout',plain:'Plain rollout',direct:'Direct',bare:'Bare',physics:'Physics'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));options('model',Object.values(names));
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(reset){
const rows=DATA.rows.map(r=>r[$('world').value]),d=rows[$('seed').value],k=Object.keys(names)[$('model').value],i=+$('clip').value,a=d.target[i];
if(reset)$('cell').value=a.indexOf(Math.max(...a));
const c=+$('cell').value;
const images=[...d.inputs[i],...d.mid[i],d.models[k].outputs[i].map(v=>v.indexOf(Math.max(...v))),a];
$('demo').innerHTML='<svg viewBox="0 0 854 217" width="100%">'+images.map((row,j)=>'<text x="1" y="'+(j*31+20)+'" font-size="13">'+['Earlier','Previous','Now','Est. now','Est. next','Forecast','Actual'][j]+'</text>'+row.map((v,h)=>'<rect x="'+(84+24*h)+'" y="'+(31*j)+'" width="23" height="28" fill="'+(v?(j<3?'hsl('+v*37+',60%,34%)':v===2?'#ad432a':'#006e6a'):'#edf0ee')+'"/>'+(v?'<text x="'+(95+h*24)+'" y="'+(j*31+19)+'" text-anchor="middle" font-size="13" fill="white">'+v+'</text>':'')).join('')).join('')+'<rect x="'+(84+24*c)+'" width="23" height="215" stroke="#be6527" stroke-width="2" fill="none"/></svg><p>Cell '+c+' · actual final count '+a[c]+'</p>'+table(['Forecast','Empty','One','Two'],[...d.stage.map((v,j)=>['Stage one '+(j?'next':'now'),...v[i][c]]),...Object.entries(names).map(([id,l])=>[l,...d.models[id].outputs[i][c]])]);
$('stats').innerHTML=table(['Method','Meeting','Exact','False','Loss'],Object.entries(names).map(([id,l])=>[l,...['meet','exact','false','loss'].map(f=>(rows.reduce((s,v)=>s+v.models[id][f],0)/rows.length).toFixed(5))]));
}
for(let id of ['world','seed','clip'])$(id).onchange=()=>draw(true);
$('model').onchange=$('cell').oninput=()=>draw(false);draw(true);
