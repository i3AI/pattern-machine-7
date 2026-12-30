const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('goal',[0,1,2])
const f=x=>x.toFixed(5),name=k=>k[0].toUpperCase()+k.slice(1),keys=Object.keys(DATA.rows[0].models)
function draw(){
let r=DATA.rows[$('seed').value],i=+$('goal').value,j=+$('item').value,h=+$('h').value
$('demo').innerHTML='<p>Name '+j+' · '+h+' presses left. Each row marks the current name in gold and names that Repeat treats the same in teal. Numbers show presses left and groups remaining.</p><svg viewBox="0 0 570 155" width="100%">'+r.models.repeat.maps.slice(1).map((g,b)=>'<text x="0" y="'+(17+25*b)+'">'+(b+1)+' · '+new Set(g).size+'</text>'+g.map((v,n)=>'<rect x="'+(68+7.7*n)+'" y="'+(4+25*b)+'" width="7" height="16" fill="'+(n===j?'#d89000':v===g[j]?'#00776f':'#ddd')+'"/>').join('')).join('')+'</svg>'+table(['Method','Group','Button 0','Button 1','Press','True policy return'],keys.map(k=>{let m=r.models[k],g=m.maps[h][j],s=m.steps[h-1],q=s.q[i][g];return [name(k),g,...q.map(f),+(q[1]>q[0]),f(s.actual[i][j])]}))+'<details><summary>Input rewards, predicted transitions and training stream</summary>'+table(['Name','Reward'],r.goals[i].map((v,n)=>[n,f(v)]))+table(['Method','Button','Next group or name','Probability'],keys.flatMap(k=>{let m=r.models[k];return m.steps[h-1].edges.filter(e=>e[0]===m.maps[h][j]).map(e=>[name(k),e[1],e[2],f(e[3])])}))+'<p>Names in order · '+r.stream.join(' ')+'</p><p>Buttons · '+r.actions.join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Method','Actions','Terms','Reward','Regret','Value error'],keys.map(k=>[name(k),...['actions','terms','reward','regret','error'].map(m=>{let v=DATA.rows.reduce((s,r)=>s+(m==='error'?r.models[k].steps[5][m]:r.models[k][m]),0)/20;return v>1?v.toFixed(1):f(v)})]))
$('h').value='6';$('item').value='0';$('seed').onchange=$('goal').onchange=$('h').oninput=$('item').oninput=draw;draw()
