const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('goal',[0,1,2])
const f=x=>x.toFixed(5),name=k=>k[0].toUpperCase()+k.slice(1),keys=Object.keys(DATA.rows[0].models)
function reset(){$('item').value=DATA.rows[$('seed').value].exception;draw()}
function draw(){
let r=DATA.rows[$('seed').value],i=+$('goal').value,j=+$('item').value,h=+$('h').value
$('demo').innerHTML='<p>Name '+j+' · reversed name '+r.exception+' · '+h+' presses left. Bars show the number of groups needed from one to six presses. Teal shows Repeat and purple shows Align.</p><svg viewBox="0 0 560 140" width="100%">'+['repeat','align'].map((k,b)=>r.models[k].steps.map((s,n)=>'<rect x="'+(18+90*n+33*b)+'" y="'+(115-3*s.groups)+'" width="30" height="'+3*s.groups+'" fill="'+(b?'#76559a':'#00776f')+'"/><text x="'+(23+90*n+33*b)+'" y="133">'+s.groups+'</text>').join('')).join('')+'</svg>'+table(['Method','Internal 0','Internal 1','Swap','Physical press','True return'],keys.map(k=>{let m=r.models[k],g=m.maps[h][j],s=m.steps[h-1],q=s.q[i][g];return [name(k),...q.map(f),m.swap[j],(+(q[1]>q[0]))^m.swap[j],f(s.actual[i][j])]}))+'<details><summary>Goal rewards and training inputs</summary>'+table(['Name','Reward'],r.goals[i].map((v,n)=>[n,f(v)]))+'<p>Changed · '+r.stream.join(' ')+'</p><p>Ordinary · '+r.ordinary.join(' ')+'</p><p>Buttons · '+r.actions.join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Method','Actions','Terms','Overall regret','Local 1','Local 6'],keys.map(k=>[name(k),...[m=>m.actions,m=>m.terms,m=>m.regret,m=>m.steps[0].local_regret,m=>m.steps[5].local_regret].map(fn=>{let v=DATA.rows.reduce((s,r)=>s+fn(r.models[k]),0)/20;return v>1?v.toFixed(1):f(v)})]))
$('h').value='1';$('seed').onchange=reset;$('goal').onchange=$('h').oninput=$('item').oninput=draw;reset()
