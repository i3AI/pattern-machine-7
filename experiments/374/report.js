const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Message','Feedback','Pooled','Online','Local','Equal'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', '),cells=['Aligned','Reversed','Disconnected']
options('item',R.map(r=>r.seed))
options('world',['Sound → Flight','Panel → Sound','Flight → Panel'])
options('twin',cells)
options('sample',['40','72','240','740','Largest Online error'])
function draw(){
 const d=+$('world').value,h=+$('twin').value,r=R[+$('item').value],e=r.examples[d][h][+$('sample').value]
 $('demo').textContent='Tick '+e.t+' · Observed source '+vec(e.observed)+' · Source comparison '+F(e.message)+' · Target '+vec(e.truth)
 $('chart').innerHTML='<svg viewBox="0 0 600 120" width="100%" role="img" aria-label="Source and target reader comparisons"><path d="M0 60H600" stroke="#999"/>'+[0,1].map(i=>'<polyline fill="none" stroke="'+['#14664b','#c45a16'][i]+'" stroke-width="1.7" points="'+r.log[d][h].slice(0,120).map((v,t)=>t*5+','+(60-54*v[i])).join(' ')+'"/>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Input','Source','Target'],['x','action','other','readers'].map((k,i)=>[['Sensors','Command','Receiver','Readers'][i],vec(e.src[k].flat()),vec(e.dst[k].flat())]))+'<p>Target history '+vec(e.history)+'</p>'
 $('pairs').innerHTML=table(['Model','Second share','Prediction','Correct answer','Squared error'],K.map((k,j)=>[k,F(e.weights[j]),vec(e.pred[j]),vec(e.truth),F(e.loss[j])]))
 $('stats').innerHTML=table(['Pairing',...K],cells.map((label,i)=>[label,...K.map((_,j)=>F(R.reduce((s,a)=>s+a.score[d][i][j],0)/R.length))]))
}
for(const id of ['item','world','twin','sample'])$(id).onchange=draw
draw()
