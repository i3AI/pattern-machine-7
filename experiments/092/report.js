const $=id=>document.getElementById(id),names={second:'Twice',first:'Once',random4:'Random ¼',random16:'Random 1/16',stride4:'Every 4',stride16:'Every 16',every:'Every tick',now:'Current only'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));options('model',Object.values(names));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const i=+$('item').value,r=DATA.rows.map(z=>z[$('world').value]),d=r[$('seed').value],a=d.inputs[i],m=d.models[Object.keys(names)[$('model').value]],t=d.ticks[i];
$('demo').innerHTML='<svg viewBox="0 0 800 42" width="100%">'+a.map((v,h)=>'<rect x="'+(25*h+1)+'" y="2" width="22" height="36" fill="'+(m.events[i][h]?'#007c72':'#34475d')+'" stroke="'+(m.last[i]===t-31+h?'#fd952f':'none')+'" stroke-width="3"/><text x="'+(25*h+12)+'" y="26" font-size="13" text-anchor="middle" fill="white">'+v+'</text>').join('')+'</svg><p>Tick '+t+' · current symbol '+a[31]+' · actual outcome '+d.actual[i]+'</p>'+table(['Method','Input','Actual','Probability'],[...[d.stage0,d.stage1].map((v,h)=>['Filter '+(h+1),v.previous[i],v.observed[i],v.forecasts[i][v.observed[i]]]),...Object.entries(names).map(([id,l])=>[l,(id==='now'?'':d.models[id].memory[i]+' then ')+a[31],d.actual[i],d.models[id].outputs[i][d.actual[i]]])]);
$('stats').innerHTML=table(['Method','All loss','Critical loss','Critical accuracy','Write rate','Recall'],Object.entries(names).map(([id,l])=>[l,...['loss','rare','acc','rate','recall'].map(f=>(r.reduce((s,v)=>s+v.models[id][f],0)/r.length).toFixed(4))]));
}
for(let id of ['world','seed','model'])$(id).onchange=draw;
$('item').oninput=draw;draw();
