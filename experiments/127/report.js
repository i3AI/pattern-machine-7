const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='379';
const names={recent:'Recent',assist:'Assist',independent:'Independent',exact:'Exact',informed:'Informed'},colors=['#00776f','#c25424','#7057ab'];
function draw(){
let r=DATA.rows[$('seed').value],j=+$('item').value,e=r.events[j],d=e.drum;
$('demo').innerHTML='<svg viewBox="0 0 763 128" width="100%">'+r.events.map((v,i)=>[v.source,v.models.recent.choice,v.models.assist.choice,v.models.independent.choice].map((x,t)=>'<rect x="'+i+'" y="'+(t*31)+'" width="1.1" height="26" fill="'+colors[x]+'"/>').join('')).join('')+'<path stroke="black" stroke-width="3" d="M'+j+' 0v125"/></svg><p>Beat '+e.beat+' · keys '+r.keys.slice(j,j+6).join(' ')+' · relevant drum '+(1+e.source)+' · '+(e.diff?'rules disagree':'rules agree')+'.</p>'+table(['Drum','Keys','Groups for keys 0–3','Predicted','True','Heard'],e.codes.map((c,i)=>[i+1,d.pair.join(' → '),c.join(' '),d.pred[i].toFixed(3),d.target[i],d.reading[i]]))+table(['Learner','Drum','Local histories 1–3','Local forecasts 1–3','Actual upper input','Bell chance','True','Heard'],Object.entries(names).map(([k,l])=>{let v=e.models[k],h=v.input.toString(k==='raw'?4:2).padStart(6,'0');return [l,v.choice===-1?'Raw keys':1+v.choice,e.options.map(x=>x.toString(2).padStart(6,'0')).join(' / '),v.alternatives.map(x=>x.toFixed(2)).join(' / '),h.slice(0,3)+' → '+h.slice(3),v.output.toFixed(3),e.truth,e.report]}));
}
$('stats').innerHTML=table(['Method','First','Switch','Second','Switch back','Return'],Object.entries(names).map(([k,l])=>[l,...['initial','change','second','back','return'].map(n=>(DATA.rows.reduce((s,r)=>s+r.stats[n].models[k].disagree,0)/DATA.rows.length).toFixed(3))]));
$('seed').onchange=draw;$('item').oninput=draw;draw();
