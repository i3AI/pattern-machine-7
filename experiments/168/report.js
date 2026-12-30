const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('tick',DATA.rows[0].snap.map(v=>v.t))
const f=x=>x.toFixed(5),name=k=>k[0].toUpperCase()+k.slice(1),keys=Object.keys(DATA.rows[0].snap[0].models)
function draw(){
let r=DATA.rows[$('seed').value],j=+$('item').value,t=r.snap[$('tick').value]
$('demo').innerHTML='<p>First goal · name '+j+' · '+(r.affected[j]?'selected for rerouting':'unchanged')+' · flagged '+(t.flag[j]?'yes':'no')+'. Each row marks this name in gold and its Rebuild peers in teal. Labels show presses left and group count.</p><svg viewBox="0 0 560 155" width="100%">'+t.maps.map((g,b)=>'<text x="0" y="'+(17+25*b)+'">'+(b+1)+' · '+new Set(g).size+'</text>'+g.map((v,n)=>'<rect x="'+(68+7.6*n)+'" y="'+(4+25*b)+'" width="7" height="16" fill="'+(n===j?'#d89000':v===g[j]?'#00776f':'#ddd')+'"/>').join('')).join('')+'</svg>'+table(['Method','First press','Expected reward','Mean regret'],keys.map(k=>{let m=t.models[k];return [name(k),m.press[j],f(m.value[j]),f(m.regret)]}))+'<details><summary>Goal and observations through checkpoint</summary>'+table(['Name','Reward'],r.goal.map((v,n)=>[n,f(v)]))+'<p>Names · '+r.train.concat(r.stream.slice(1,t.t+1)).join(' ')+'</p><p>Buttons · '+r.actions.slice(0,8192+t.t).join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Method','All','Changed','Other','Actions','Terms','Restored'],keys.map(k=>[name(k),...['regret','affected','other','actions','terms','restored'].map(m=>{let y=DATA.rows.reduce((s,r)=>s+r.snap[m==='restored'?6:3].models[k][m==='restored'?'regret':m],0)/20;return y>1?y.toFixed(1):f(y)})]))
$('item').value='0';$('tick').value='3';$('seed').onchange=$('tick').onchange=$('item').oninput=draw;draw()
