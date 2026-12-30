const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed))
const f=x=>x.toFixed(5),name=k=>k[0].toUpperCase()+k.slice(1),keys=Object.keys(DATA.rows[0].button.models)
function reset(){$('item').value=DATA.rows[$('seed').value].rare_name;draw()}
function draw(){
let r=DATA.rows[$('seed').value],j=+$('item').value,h=+$('h').value,w=r[$('world').value],m=w.models
$('demo').innerHTML='<p>First goal · name '+j+' · '+h+' presses left · fees for physical buttons 0 and 1 are '+w.fee[j].join(' and ')+'. Teal marks peers in the same group. Gold marks this display.</p><svg viewBox="0 0 550 85" width="100%">'+['physical','late','joint'].map((k,b)=>{let g=m[k].steps[h-1].map;return '<text x="0" y="'+(18+28*b)+'">'+name(k)+'</text>'+g.map((v,n)=>'<rect x="'+(78+n*7.3)+'" y="'+(4+28*b)+'" width="6" height="18" fill="'+(n===j?'#d89000':v===g[j]?'#00776f':'#ddd')+'"/>').join('')}).join('')+'</svg>'+table(['Method','Planned internal values','Swap','Physical press','Fee paid','True net return'],keys.map(k=>{let s=m[k].steps[h-1],g=s.map[j],b=s.press[j];return [name(k),s.q[g].map(f).join(', '),s.swap[j],b,w.fee[j][b],f(s.actual[j])]}))+'<details><summary>First goal, observed fees and training stream</summary>'+table(['Name','Reward','Fee 0','Fee 1'],r.goals.map((v,n)=>[n,f(v),...w.fee[n]]))+'<p>Names · '+r.stream.join(' ')+'</p><p>Buttons · '+r.actions.join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Rule','Method','Actions','Terms','Regret','Local','Setup'],['button','rare','effect'].flatMap(w=>keys.map(k=>[w,name(k),...[m=>m.actions,m=>m.terms,m=>m.regret,m=>m.local,m=>['raw','oracle'].includes(k)?0:2*(4096+m.steps.slice(0,5).reduce((a,t)=>a+t.groups**2,0))].map(fn=>{let v=DATA.rows.reduce((s,r)=>s+fn(r[w].models[k]),0)/20;return v>1?v.toFixed(1):f(v)})])))
$('h').value='6';$('seed').onchange=reset;$('world').onchange=$('h').oninput=$('item').oninput=draw;reset()
