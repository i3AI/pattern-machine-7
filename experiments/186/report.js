const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('state',DATA.rows[0].states.map(v=>v.join(', ')));options('goal',[1,2,3,4])
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(5)
function draw(){
let r=DATA.rows[$('seed').value],j=+$('state').value,i=+$('goal').value,v=r.states[j]
$('demo').innerHTML='<svg viewBox="0 0 580 158" width="100%"><circle cx="80" cy="80" r="60" fill="none" stroke="#aaa" stroke-width="3"/>'+Array.from({length:8},(_,n)=>{let x=80+60*Math.sin(n*Math.PI/4),y=80-60*Math.cos(n*Math.PI/4);return '<circle cx="'+x+'" cy="'+y+'" r="13" fill="'+(v[0]===n?'#ffc05c':v[1]===n?'#74cabc':'#ddd')+'"/><text x="'+x+'" y="'+(y+5)+'" text-anchor="middle">'+n+'</text>'}).join('')+r.inputs[j].map((x,n)=>{let y=70*x/Math.max(...r.inputs[j].map(Math.abs));return '<rect x="'+(175+4*n)+'" y="'+(80-Math.max(y,0))+'" width="3" height="'+Math.abs(y)+'" fill="#00776f"/>'}).join('')+'</svg>'+table(['Method','Code','Reward now','Wait','Move','Choice'],[...keys,'optimal'].map(k=>{let m=r.models[k],c=m?m.codes[j]:null,q=(m?m.q[c]:r.optimal[j]).map(x=>x[i]);return [k,c??'—',f(m?m.reward[c][i]:r.target[j][i]),...q.map(f),q[1]>q[0]?'Move':'Wait']}))+'<details><summary>Sensor input and training examples for both stages</summary><p>'+r.inputs[j].map(f).join(' ')+'</p>'+r.examples.map((a,h)=>'<h4>Stage '+(h+1)+'</h4>'+table(['Button','Standardized input','Forecast','Observed next'],a.map((e,b)=>[b,...[e.input,e.forecast,e.next].map(v=>v.map(f).join(' '))]))).join('')+'</details>'
}
$('stats').innerHTML=table(['Method','Groups','Closure error','Distance regret','Exact pair regret','Action values'],keys.map(k=>[k,...['n','closure','relative','absolute','actions'].map(x=>f(DATA.rows.reduce((s,r)=>s+r.models[k][x],0)/DATA.rows.length))]))
for(let id of ['seed','state','goal'])$(id).onchange=draw;draw()
