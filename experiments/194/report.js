const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('state',DATA.rows[0].states.map(v=>v.join(', ')));const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(5)
options('method',keys)
function goals(){options('goal',DATA.rows[$('seed').value].family.map((t,i)=>(i+1)+' · '+(t?'stock':'exact')));draw()}
function draw(){
let r=DATA.rows[$('seed').value],j=+$('state').value,i=+$('goal').value,v=r.states[j],c=r.codes[j],chosen=r.models[keys[$('method').value]]
$('demo').innerHTML='<svg viewBox="0 0 580 158" width="100%"><text x="8" y="30">Station '+v[1]+'</text>'+[0,1,2].map(t=>'<rect x="8" y="'+(110-32*t)+'" width="120" height="28" fill="'+(v[0]>t?'#00776f':'#ddd')+'"/>').join('')+r.inputs[j].map((x,n)=>{let y=70*x/Math.max(...r.inputs[j].map(Math.abs));return '<rect x="'+(175+4*n)+'" y="'+(80-Math.max(y,0))+'" width="3" height="'+Math.abs(y)+'" fill="#00776f"/>'}).join('')+'</svg><details><summary>80 sensor readings</summary>'+r.inputs[j].map(f).join(' ')+'</details><p>Fine code '+c+' · upper code '+r.upper[c]+' · selected map '+(chosen.use[i]?'Stock':'Detailed')+'</p>'+table(['Situation','Fine code','Stock code','Query order','Reward shown','True reward'],r.states.map(([x,s],h)=>{let l=chosen.support[i].indexOf(h);return [(j===h?'→ ':'')+x+' at station '+s,r.codes[h],r.upper[r.codes[h]],l<0?'—':l+1,l<0?'hidden':chosen.labels[i][l],r.goals[i][h]]}))+table(['Method','Reward now','Add','Remove','Choice'],[...keys,'optimal'].map(k=>{let m=r.models[k],q=m?m.q[i][c]:r.optimal[i][j];return [k,f(m?m.reward[i][c]:r.goals[i][j]),...q.map(f),q[1]>q[0]?'Remove':'Add']}))
}
$('stats').innerHTML=table(['Method','Regret','Stock rules','Exact rules','Hidden reward error','Stock use on exact rules'],keys.map(k=>[k,...['regret','stock','exact','error','miss'].map(x=>f(DATA.rows.reduce((s,r)=>s+r.models[k][x],0)/DATA.rows.length))]))
$('seed').onchange=goals;for(let id of ['state','goal','method'])$(id).onchange=draw;goals()
