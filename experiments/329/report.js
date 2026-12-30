const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Live','Align','Repair','Fixed','Joint'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('period',[1,2,3,4]);options('sample',['First','Largest Align loss','Largest Align gain over Live'])
function draw(){
 const r=R[+$('item').value],e=r.examples[3*(+$('period').value)+(+$('sample').value)]
 $('demo').textContent='Tick '+(e.t+1)+'. Goal weights ['+vec(e.goal)+']. True effects for the positive button ['+e.truth.join(', ')+'] at delays '+r.lag.join(' and ')+'. Estimated delays use the final period.'
 $('pairs').innerHTML=table(['Method','Predicted effects','Button','Regret','Estimated delays'],K.map((k,i)=>[k,vec(e.pred[i]),e.pick[i],F(e.loss[i]),r.delays[i].join(', ')]))
 $('inputs').innerHTML=table(['Input or message','Left','Right'],[['Raw · Joint',...e.x.map(vec)],...e.messages.map((v,i)=>[['Live and Repair','Align','Fixed'][i],...v.map(vec)])])
 const cell=x=>'<span style="padding:5px;background:rgba(216,119,54,'+x*.8+')">'+F(x)+'</span>'
 $('stats').innerHTML=table(['Method','First','Second','Third','Last','Passed'],K.map((k,i)=>[k,...[0,1,2,3].map(j=>cell(R.reduce((s,r)=>s+r.windows[j][i],0)/R.length)),R.filter(r=>r.passed[i]).length+'/20']))
}
for(const id of ['item','period','sample'])$(id).onchange=draw
draw()
