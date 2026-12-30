const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('state',DATA.rows[0].states.map(v=>v.join(', ')));options('goal',[0,1,2,3])
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(5)
function draw(){
let r=DATA.rows[$('seed').value],j=+$('state').value,i=+$('goal').value,v=r.states[j]
$('demo').innerHTML='<svg viewBox="0 0 580 158" width="100%"><text x="8" y="30">Station '+v[1]+'</text>'+[0,1,2].map(t=>'<rect x="8" y="'+(110-32*t)+'" width="120" height="28" fill="'+(v[0]>t?'#00776f':'#ddd')+'"/>').join('')+r.inputs[j].map((x,n)=>{let y=70*x/Math.max(...r.inputs[j].map(Math.abs));return '<rect x="'+(175+4*n)+'" y="'+(80-Math.max(y,0))+'" width="3" height="'+Math.abs(y)+'" fill="#00776f"/>'}).join('')+'</svg><details><summary>80 sensor readings</summary>'+r.inputs[j].map(f).join(' ')+'</details><p>Learned symbol '+r.models.raw.codes[j]+' · exact group counts for Parallel, Scaled, Peak '+r.exact.join(', ')+'</p>'+table(['Pass','Question','Groups','Gain','Effect','Selected'],r.selection.flatMap((v,h)=>v.scores.map((t,i)=>[h+1,['Identity','Persistence'][i],t.n,f(t.gain),f(t.effect),i===v.choice?'Yes':'No'])))+table(['Method','Code','Reward now','Add','Remove','Choice'],[...keys,'optimal'].map(k=>{let m=r.models[k],c=m?m.codes[j]:null,q=(m?m.q[c]:r.optimal[j]).map(x=>x[i]);return [k,c??'—',f(m?m.reward[c][i]:r.target[j][i]),...q.map(f),q[1]>q[0]?'Remove':'Add']}))
}
$('stats').innerHTML=table(['Method','Groups','Closure error','Stock regret','Exact regret','Action values'],keys.map(k=>[k,...['n','closure','relative','absolute','actions'].map(x=>f(DATA.rows.reduce((s,r)=>s+r.models[k][x],0)/DATA.rows.length))]))
for(let id of ['seed','state','goal'])$(id).onchange=draw;draw()
