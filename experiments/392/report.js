const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Precision','Prior','Evidence','Half','Pooled','Observed'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('path',['Ordinary','Occasionally stale'])
options('sample',R[0].examples[0].map((e,i)=>e.b+' · '+['first','selected for disruption','worst readings','worst movement'][i%4]))
options('receiver',[1,2,3,4]);options('probe',[4,5,6,7,8])
options('unit',Array.from({length:8},(_,i)=>(i<4?'Source ':'Receiver ')+(i%4+1)))
function draw(){
 const h=+$('path').value,e=R[+$('item').value].examples[h][+$('sample').value],j=+$('receiver').value,k=3+ +$('probe').value,d=+$('unit').value
 $('demo').textContent='Batch '+e.b+' · Group '+e.k+' · Context '+(e.shock?'stale':'current')+' · Movement command '+F(e.action)+' · First three readings '+vec(e.seen[j])
 $('chart').innerHTML=e.gain.map((v,i)=>'<p>Receiver '+(i+1)+' · '+(100*v).toFixed(1)+'% current</p><div style="background:#285989"><div style="height:10px;width:'+100*v+'%;background:#13775b"></div></div>').join('')
 $('inputs').innerHTML=table(['Probe','Local prediction','Reading'],e.inputs[d].map((x,i)=>[vec(x),F(e.local[d][i]),F(e.readings[d][i])]))+table(['Source inputs','Upper prediction','Actual messages'],[[vec(e.x),vec(e.upper),vec(e.msg[5])]])+table(['Context','Value'],[['Recent',vec(e.h)],['Old',vec(e.wrong)],['Prior variance',F(e.var[j])],['Estimated noise variance',F(e.noise[j])] ])
 $('pairs').innerHTML=table(['Model','Receiver message','Reading','Actual','Movement','Actual'],K.map((x,i)=>[x,F(e.msg[i][j]),F(e.pred[i][j][k]),F(e.truth[j][k]),F(e.device[i]),F(e.target)]))
 $('stats').innerHTML=table(['Model','Reading error','Movement error'],K.map((x,i)=>[x,...[0,1].map(j=>F(R.reduce((s,r)=>s+r.score[h][j][i],0)/R.length))]))
}
for(const id of ['path','item','unit','sample','receiver','probe'])$(id).onchange=draw
draw()
