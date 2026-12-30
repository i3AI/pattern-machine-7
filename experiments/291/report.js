const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ring','stock','register','dial'],K=Object.keys(R[0].ring.models),fmt=v=>v.map(x=>x.toFixed(3)).join(' · '),avg=f=>R.reduce((s,r)=>s+f(r),0)/R.length
options('world',W);options('item',R.map(r=>r.seed));$('world').value='2'
function draw(){
 const w=W[$('world').value],r=R[$('item').value][w],h=r.history,a=$('a').value,b=$('b').value
 $('demo').innerHTML='<p>Reading '+h[0]+' → button '+h[1]+' → reading '+h[2]+' → button '+h[3]+' → reading '+h[4]+'. This history occurs '+(r.weight*100).toFixed(3)+'% of the time and has the largest summed discrepancy between Repeat and Matched for this run.</p>'+table(['First forecasts','Button 0','Button 1'],[r.first,r.second].map((v,i)=>[i?'Current':'Previous',...v.map(fmt)]))
 $('pairs').innerHTML=table(['Method','Reading 0','Reading 1','Reading 2','Reading 3'],K.map(k=>[k,...r.models[k].pred[a][b].map(x=>x.toFixed(5))]))
 $('decision').innerHTML='<h3>Decisions in '+w+'</h3><p>Regret is lost expected payoff relative to the best button given three readings. Each run uses 64 random payoff lists, with the second button supplied.</p>'+table(['Method','Excess squared loss','Regret'],K.map(k=>[k,...['loss','regret'].map(j=>avg(t=>t[w].models[k][j]).toFixed(6))]))
}
$('stats').innerHTML=table(['World','Input loss','Target loss','Input in gold · target in teal'],W.map(w=>{let a=avg(r=>r[w].inputs),b=avg(r=>r[w].target);return [w,a.toFixed(6),b.toFixed(6),'<div style="width:210px;height:14px;background:#168277"><div style="background:#e9ac43;height:14px;width:'+100*a/(a+b)+'%"></div></div>']}))
for(const id of ['item','world','a','b'])$(id).onchange=draw
draw()
