const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Passive','Focus','Explore','Guided'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', '),colors=['#345795','#ca6116','#177454','#8055a1']
options('port',['Panel','Sound'])
options('item',R.map(r=>r.seed))
options('world',['Changed','Unchanged'])
options('motor',['Motor A','Motor B','Independent device'])
options('sample',R[0].ports[0].rows[0][0].examples.map((e,i)=>e.b+' · '+['first','fourth','worst A per policy'][i%3]))
function draw(){
 const h=+$('world').value,d=+$('motor').value,r=R[+$('item').value].ports[+$('port').value].rows[h],ex=r.map(t=>t.examples[+$('sample').value]),m=Math.max(...r.flatMap(t=>t.log.map(a=>a[d])))
 $('demo').textContent='Batch '+ex[0].b+' · Chart maximum '+F(m)+' · Second signal accepted after batch '+r.map((x,i)=>K[i]+' '+(x.added<0?'never':x.added)).join(', ')
 $('chart').innerHTML='<svg viewBox="0 0 704 180" width="100%" role="img" aria-label="Batch errors"><rect x="192" width="128" height="180" fill="#ddd"/>'+r.map((q,k)=>'<polyline fill="none" stroke="'+colors[k]+'" stroke-width="1.7" points="'+q.log.map((t,i)=>2*i+','+(178-174*t[d]/m)).join(' ')+'"/>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Policy','Readings','Action','Mean prediction','Reading','Motor command','Query'],ex.map((e,j)=>[K[j],vec(e.sensor),vec(e.action),F(e.base),F(e.observed),F(e.cmd),vec(e.test)]))
 $('pairs').innerHTML=table(['Policy','Trial','Estimated effects','Prediction','Target','Squared error'],ex.map((e,j)=>[K[j],e.k,vec(e.code),F(e.pred[d]),F(e.truth[d]),F(e.loss[d])]))
 $('stats').innerHTML=table(['Policy','Early A','Final A','Final B','Independent'],K.map((label,i)=>[label,...[0,1,2,3].map(j=>F(R.reduce((s,a)=>s+(j?a.ports[+$('port').value].rows[h][i].score[j-1]:a.ports[+$('port').value].rows[h][i].before),0)/R.length))]))
}
for(const id of ['port','item','world','motor','sample'])$(id).onchange=draw
draw()
