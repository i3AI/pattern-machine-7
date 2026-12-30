const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('tick',['512 changed','1024 changed','1024 restored'])
const f=x=>x.toFixed(5),name=k=>k.toUpperCase(),keys=Object.keys(DATA.rows[0].snap[0].models)
function draw(){
let r=DATA.rows[$('seed').value],j=+$('item').value,t=r.snap[$('tick').value]
$('demo').innerHTML='<p>Name '+j+' · '+(r.affected[j]?'selected for rerouting':'unchanged')+' · flagged '+(t.flag[j]?'yes':'no')+'. Gold marks this name. Teal marks its estimated peers and purple its peers under true dynamics with six presses left.</p><svg viewBox="0 0 570 60" width="100%">'+['ee','te'].map((k,b)=>{let g=t.models[k].maps[5];return '<text x="0" y="'+(17+27*b)+'">'+name(k)+'</text>'+g.map((v,n)=>'<rect x="'+(45+8*n)+'" y="'+(4+27*b)+'" width="7" height="16" fill="'+(n===j?'#d89000':v===g[j]?b?'#8055a3':'#00776f':'#ddd')+'"/>').join('')}).join('')+'</svg>'+table(['Method','First press','Expected reward','Prediction errors by button'],keys.map(k=>{let m=t.models[k];return [name(k),m.press[j],f(m.value[j]),m.individual[j].map(f).join(', ')]}))+'<details><summary>First goal and observed inputs</summary>'+table(['Name','Reward'],r.goal.map((v,n)=>[n,f(v)]))+'<p>Names · '+r.train.concat(r.stream.slice(1,t.t+1)).join(' ')+'</p><p>Buttons · '+r.actions.slice(0,8192+t.t).join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Method','Early','Later','Restored','Actions','Probability error'],keys.map(k=>[name(k),...[[0,'regret'],[1,'regret'],[2,'regret'],[1,'actions'],[1,'tv']].map(([i,m])=>{let y=DATA.rows.reduce((s,r)=>s+r.snap[i].models[k][m],0)/20;return y>1?y.toFixed(1):f(y)})]))
$('item').value='0';$('tick').value='1';$('seed').onchange=$('tick').onchange=$('item').oninput=draw;draw()
