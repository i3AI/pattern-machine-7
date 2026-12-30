const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('sensor').value='0';$('item').value='0';
const names={repeat:'Repeat',first:'First',direct:'Direct',same:'Same',still:'Still',smooth:'Smooth',pooled:'Pooled',given:'Given',ridge:'Ridge'};
function draw(){
let r=DATA.rows[$('seed').value],n=$('world').value,d=r[n],j=+$('sensor').value,i=+$('item').value;
$('demo').innerHTML='<svg viewBox="0 0 690 192" width="100%">'+[['Wiring',r.bundle],['True part',r.part],['First',d.first],['True device',r.device],['Repeat',d.models.repeat.group],['Smooth',d.models.smooth.group]].map(([l,g],b)=>'<text x="0" y="'+(b*32+22)+'">'+l+'</text>'+g.map((x,k)=>'<rect x="'+(110+12*k)+'" y="'+(b*32+3)+'" width="10" height="25" rx="2" fill="'+(k===j?'#c25424':x===g[j]?'#00776f':'#d1d7dc')+'"/>').join('')).join('')+'</svg><p>Sensor '+j+' · test tick '+i+' · forecast tick '+(i+16)+'.</p>'+table(['Model','Number of peers','Forecast','Expected','Observed'],Object.entries(names).map(([k,l])=>{let m=d.models[k];return [l,m.group?m.group.filter(x=>x===m.group[j]).length-1:47,...[m.outputs[i][j],r.expected[i][j],d.actual[i][j]].map(x=>x.toFixed(3))]}))+'<details><summary>All current inputs and fitted weights</summary>'+table(['Sensor','Reading',...Object.values(names)],d.inputs[i].map((x,k)=>[k,k===j?'Hidden':x.toFixed(3),...Object.keys(names).map(a=>d.models[a].weights[k][j].toFixed(3))]))+'</details>';
$('stats').innerHTML=table(['Method','Part F1','Device F1','Expected error','Observed error'],Object.entries(names).map(([k,l])=>[l,...['part','device','mse','observed'].map(f=>d.models[k][f]==null?'—':(DATA.rows.reduce((s,x)=>s+x[n].models[k][f],0)/DATA.rows.length).toFixed(4))]));
}
for(let id of ['world','seed'])$(id).onchange=draw;
for(let id of ['sensor','item'])$(id).oninput=draw;draw();
