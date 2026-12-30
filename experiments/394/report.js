const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Partial','Prior','Evidence','Half','Pooled','Full'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('path',['Partial','Full'])
options('sample',R[0].examples.map((e,i)=>e.b+' · '+['first','worst readings','worst movement'][i%3]))
options('receiver',[1,2,3,4]);options('probe',[6,7,8])
options('unit',Array.from({length:8},(_,i)=>(i<4?'Source ':'Receiver ')+(i%3+1)))
function draw(){
 const h=+$('path').value,e=R[+$('item').value].examples[+$('sample').value],j=+$('receiver').value,k=5+ +$('probe').value,d=+$('unit').value
 const u=e.details[h],seen=d<4||h?e.readings[d]:[...e.seen[d-4],...e.readings[d].slice(3,5)]
 $('demo').textContent='Batch '+e.b+' · Group '+e.k+' · Movement command '+F(e.action)+' · First three readings '+vec(e.seen[j])
 $('chart').innerHTML=u.gain.map((v,i)=>'<p>Receiver '+(i+1)+' · '+(100*v).toFixed(1)+'% current</p><div style="background:#285989"><div style="height:10px;width:'+100*v+'%;background:#13775b"></div></div>').join('')
 $('inputs').innerHTML=table(['Probe','Local forecast','Available reading'],seen.map((v,i)=>[vec(e.inputs[d][i]),F(u.local[d][i]),F(v)]))+table(['Source inputs','Upper forecast','Observed messages','Prior context'],[[vec(u.x),vec(u.upper),vec(u.actual),vec(u.h)]])
 $('pairs').innerHTML=table(['Model','Receiver message','Reading','Actual','Movement','Actual'],K.map((x,i)=>[x,F(e.msg[i][j]),F(e.pred[i][j][k]),F(e.truth[j][k]),F(e.device[i]),F(e.target)]))
 $('stats').innerHTML=table(['Model','Reading error','Movement error'],K.map((x,i)=>[x,...[0,1].map(j=>F(R.reduce((s,r)=>s+r.score[j][i],0)/R.length))]))
}
for(const id of ['path','item','unit','sample','receiver','probe'])$(id).onchange=draw
draw()
