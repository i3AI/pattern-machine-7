const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=Object.keys(R[0].models),N=['north','south','west','east'],wall=v=>N.filter((_,i)=>v&(1<<i)).join(', ')||'open',avg=f=>R.reduce((s,r)=>s+f(r),0)/R.length
options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6])
function draw(){
 const r=R[$('item').value],i=$('sample').value
 $('demo').innerHTML='<p>Dark edges indicate walls. Each arrow names the attempted move. The green square shows the actual outcome.</p><div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap">'+[...r.views[i],r.target[i]].map((v,j)=>'<svg width="48" height="48" viewBox="0 0 48 48"><title>'+wall(v)+'</title><rect x="3" y="3" width="42" height="42" fill="'+(j===9?'#91d5ad':'#e1eafa')+'"/>'+['M3 3H45','M3 45H45','M3 3V45','M45 3V45'].map((d,a)=>v&(1<<a)?'<path d="'+d+'" stroke="#142930" stroke-width="5"/>':'').join('')+'</svg>'+(j<9?'<b>'+['↑','↓','←','→'][r.actions[i][j]]+'</b>':'')).join('')+'</div><p>Actual walls after the last move · '+wall(r.target[i])+'</p>'
 $('pairs').innerHTML=table(['Model','Probability assigned to actual walls'],K.map(k=>[k,(100*r.models[k].pred[i]).toFixed(3)+'%']))
}
$('stats').innerHTML=table(['Model','Bits','Maps','Count rows','Growth','Total rows'],K.map(k=>[k,avg(r=>r.models[k].loss).toFixed(4),...['maps',m=>m.counts[1],m=>m.counts[1]-m.counts[0],'total'].map(a=>Math.round(avg(r=>typeof a==='string'?r.models[k][a]:a(r.models[k]))))]))
$('item').onchange=draw;$('sample').onchange=draw;draw()
