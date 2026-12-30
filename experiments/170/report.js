const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed))
const f=x=>x.toFixed(5)
function draw(){
let r=DATA.rows[$('seed').value],j=+$('item').value,w=r[$('world').value],d=w.depth,max=Math.max(1e-9,...w.score.map(([a,b])=>Math.abs(a-b)))
$('demo').innerHTML='<p>First goal · display '+j+' · chosen depth '+d+'. Each bar shows the change in prediction error. Teal above the line improves prediction. Orange below it makes prediction worse. Faded checks took place only for comparison.</p><svg viewBox="0 0 550 160" width="100%"><path d="M0 70H550" stroke="#666"/>'+w.score.map(([a,b],i)=>'<rect x="'+(12+90*i)+'" y="'+(70-65*Math.max(0,a-b)/max)+'" width="70" height="'+65*Math.abs(a-b)/max+'" opacity="'+(i>d?.35:1)+'" fill="'+(a>b?'#00776f':'#d89000')+'"/><text x="'+(44+i*90)+'" y="156">'+(i+1)+'</text>').join('')+'</svg>'+table(['Depth','Keep error','Merge error','First press','Expected reward','Actions'],w.models.map((m,i)=>[i===d?i+' chosen':i,...(i?w.score[i-1].map(f):['—','—']),m.press[j],f(m.value[j]),m.actions]))+'<details><summary>First goal and inputs</summary>'+table(['Name','Reward'],r.goal.map((v,n)=>[n,f(v)]))+'<p>Training · '+r.train.concat(w.stream.slice(1,1537)).join(' ')+'</p><p>Validation · '+w.stream.slice(1536).join(' ')+'</p><p>Buttons · '+r.actions.join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Depth','Stable','Changed'],['Flat',1,2,3,4,5,'Full','Validation','Opposite','Reference'].map((k,i)=>[k,...['stable','changed'].map(w=>['regret','actions','terms'].map(m=>{let v=DATA.rows.reduce((s,r)=>s+r[w].models[i<7?i:i===7?r[w].depth:i===8?r[w==='stable'?'changed':'stable'].depth:r[w].reference][m],0)/20;return v>1?v.toFixed(1):f(v)}).join(' / '))]))
$('item').value='0';$('seed').onchange=$('world').onchange=$('item').oninput=draw;draw()
