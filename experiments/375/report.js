const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Lag','Variance','Shuffle','Endpoints','Truth','Average','Disconnected'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', '),cells=['Sound → Flight','Panel → Sound','Flight → Panel']
options('item',R.map(r=>r.seed))
options('world',cells)
options('sample',['20487','20587','20987','22487','Largest Lag error'])
function draw(){
 const d=+$('world').value,r=R[+$('item').value],e=r.examples[d][+$('sample').value]
 $('demo').textContent='Trial '+e.t+' · Observed source '+vec(e.observed)+' · Hidden dial '+F(e.hidden)+' · Target '+vec(e.truth)
 $('chart').innerHTML=r.corr[d].map((v,i)=>'<div style="margin:12px 0">'+K[i]+' · '+F(v)+'<div style="background:#e5eceb"><div style="height:12px;background:#14664b;width:'+100*v+'%"></div></div></div>').join('')
 $('inputs').innerHTML=table(['Input','Source','Target'],['x','action','other'].map((k,i)=>[['Sensors','Command','Receiver'][i],vec(e.src[k]),vec(e.dst[k])]))+table(['Source predictor','Prediction','Actual mixed answer'],[['Average response',vec(e.base),vec(e.observed)],['Separate responses',e.known.map(vec).join(' / '),vec(e.observed)]])
 $('pairs').innerHTML=table(['Model','Message','Prediction','Correct answer','Squared error'],K.map((k,j)=>[k,e.codes[j]===null?'—':F(e.codes[j]),vec(e.pred[j]),vec(e.truth),F(e.loss[j])]))
 $('stats').innerHTML=table(['Method',...cells],K.map((label,i)=>[label,...cells.map((_,j)=>F(R.reduce((s,a)=>s+a.score[j][i],0)/R.length))]))
}
for(const id of ['item','world','sample'])$(id).onchange=draw
draw()
