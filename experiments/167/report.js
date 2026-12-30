const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('goal',[0,1]);options('tick',DATA.rows[0].swap.snap.map(v=>v.t))
const f=x=>x.toFixed(4),name=k=>k[0].toUpperCase()+k.slice(1),keys=Object.keys(DATA.rows[0].swap.snap[0].models)
function reset(){$('item').value=DATA.rows[$('seed').value].affected.indexOf(true);draw()}
function draw(){
let r=DATA.rows[$('seed').value],i=+$('goal').value,j=+$('item').value,w=r[$('world').value],t=w.snap[$('tick').value],x=b=>10+b*540/4608
$('demo').innerHTML='<p>Name '+j+' · '+(r.affected[j]?'selected for change':'unchanged')+' · estimated swap chance '+f(t.belief[j])+' · new destination seen '+(t.flag[j]?'yes':'no')+'. Regret over time for this run. Teal is Local, purple is Recent. Shading marks the changed period. Lines connect checkpoints.</p><svg viewBox="0 0 570 158" width="100%"><rect x="70" y="5" width="240" height="140" fill="#f8e5ce"/>'+['local','recent'].map((k,b)=>'<polyline fill="none" stroke="'+(b?'#8055a3':'#00776f')+'" stroke-width="3" points="'+w.snap.map(s=>x(s.t)+','+(145-500*s.models[k].regret)).join(' ')+'"/>').join('')+'<path d="M'+x(t.t)+' 0v150" stroke="black"/></svg>'+table(['Method','First press','Expected reward','Mean regret'],keys.map(k=>{let m=t.models[k];return [name(k),m.press[i][j],f(m.value[i][j]),f(m.regret)]}))+'<details><summary>Goal and observations through checkpoint</summary>'+table(['Name','Reward'],r.goals[i].map((v,n)=>[n,f(v)]))+'<p>Names · '+r.train.concat(w.stream.slice(1,t.t+1)).join(' ')+'</p><p>Buttons · '+r.actions.slice(0,8192+t.t).join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Method','Swap','Route','Swap restored','Route restored','Route affected','Route other'],keys.map(k=>[name(k),...[['swap',4],['route',4],['swap',8],['route',8],['route',4,'affected'],['route',4,'other']].map(([w,i,m])=>f(DATA.rows.reduce((s,r)=>s+r[w].snap[i].models[k][m||'regret'],0)/20))]))
$('tick').value='4';$('seed').onchange=reset;$('world').onchange=$('goal').onchange=$('tick').onchange=$('item').oninput=draw;reset()
