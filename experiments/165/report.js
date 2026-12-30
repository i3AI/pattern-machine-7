const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('goal',[0,1,2])
const f=x=>x.toFixed(5),name=k=>k[0].toUpperCase()+k.slice(1),keys=Object.keys(DATA.rows[0].single.free)
function reset(){$('item').value=DATA.rows[$('seed').value].exception;draw()}
function draw(){
let r=DATA.rows[$('seed').value],i=+$('goal').value,j=+$('item').value,h=+$('h').value,w=r[$('world').value],m=w[$('fee').value]
$('demo').innerHTML='<p>Name '+j+' · '+h+' presses left. Each row shows the physical button that Each uses for internal choice 0. Teal means 0 and purple means 1. Gold outlines the selected display.</p><svg viewBox="0 0 550 152" width="100%">'+m.each.steps.map((s,b)=>'<text x="0" y="'+(17+25*b)+'">'+(b+1)+'</text>'+s.swap.map((v,n)=>'<rect x="'+(25+n*8)+'" y="'+(3+25*b)+'" width="7" height="18" stroke="'+(n===j?'#d89000':'none')+'" stroke-width="3" fill="'+(v?'#86549f':'#00776f')+'"/>').join('')).join('')+'</svg>'+table(['Method','Internal values 0, 1','Average fees','Swap','Press','Actual fee','True return'],keys.map(k=>{let s=m[k].steps[h-1],g=s.map[j],q=s.q[i][g],b=(+(q[1]>q[0]))^s.swap[j];return [name(k),q.map(f).join(', '),s.fees[g].map(f).join(', '),s.swap[j],b,$('fee').value==='paid'?b*.1:0,f(s.actual[i][j])]}))+'<details><summary>Input rewards and training stream</summary>'+table(['Name','Reward'],r.goals[i].map((v,n)=>[n,f(v)]))+'<p>Names · '+w.stream.join(' ')+'</p><p>Buttons · '+r.actions.join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Wiring','Method','Actions','Terms','Free','Paid','Paid local'],['single','scattered'].flatMap(w=>keys.map(k=>[w,name(k),...[r=>r.free[k].actions,r=>r.free[k].terms,r=>r.free[k].regret,r=>r.paid[k].regret,r=>r.paid[k].local].map(fn=>{let v=DATA.rows.reduce((s,r)=>s+fn(r[w]),0)/20;return v>1?v.toFixed(1):f(v)})])))
$('h').value='6';$('seed').onchange=reset;for(let id of ['world','fee','goal'])$(id).onchange=draw;$('h').oninput=$('item').oninput=draw;reset()
