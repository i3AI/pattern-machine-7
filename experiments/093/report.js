const $=id=>document.getElementById(id),names={repeat:'Twice',once:'Once',matched:'Matched once',rare:'Rare',direct:'Direct',given:'Given'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));options('model',Object.values(names));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const i=+$('item').value,r=DATA.rows.map(z=>z[$('world').value]),d=r[$('seed').value],m=d.models[Object.keys(names)[$('model').value]];
$('demo').innerHTML=d.examples.map((rows,j)=>{
const e=rows[i],v=m.examples[j][i];
return '<svg viewBox="0 0 760 42" width="100%">'+e.input.map((x,h)=>'<rect x="'+(h*26)+'" width="25" height="38" fill="'+(v.writes.includes(h)?'#007c72':'#34475d')+'"/><text x="'+(h*26+12)+'" y="24" text-anchor="middle" fill="white">'+x+'</text>').join('')+'</svg>'+table(['Method','Memory','Age','Center','Up','Down','Actual'],Object.entries(names).map(([id,l])=>{const o=d.models[id].examples[j][i];return [l,o.memory,o.lag,...o.pred,e.answer===1?'Up':'Down']}));
}).join('');
$('stats').innerHTML=table(['Method','Paired','Loss','Write rate','Current green','Earlier lap'],Object.entries(names).map(([id,l])=>[l,...['paired','loss','rate','exact','stale'].map(f=>(r.reduce((s,v)=>s+v.models[id][f],0)/r.length).toFixed(4))]));
}
for(let id of ['world','seed','model'])$(id).onchange=draw;
$('item').oninput=draw;draw();
