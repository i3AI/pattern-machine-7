const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Loop','Open','Evidence loop','Hold','Local','Reveal'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('sample',R[0].examples.map((e,i)=>e.b+' · '+['first','group 17','last','worst readings','worst movement'][i%5]))
options('receiver',[1,2,3,4]);options('probe',[4,5,6,7,8])
options('unit',Array.from({length:8},(_,i)=>(i<4?'Source ':'Receiver ')+(i%4+1)))
function draw(){
 const r=R[+$('item').value],e=r.examples[+$('sample').value],j=+$('receiver').value,k=3+ +$('probe').value,d=+$('unit').value
 const curves=[0,2,3].map(j=>Array.from({length:16},(_,k)=>r.log.reduce((a,l)=>a+l.slice(k*4,k*4+4).reduce((s,v)=>s+v[0][j],0),0)/128)),m=Math.max(...curves.flat())
 $('demo').textContent='Batch '+e.b+' · Group '+(e.k+1)+' · Chart maximum '+F(m)+' · First three readings '+vec(e.seen[j])+' · Movement command '+F(e.action)
 $('chart').innerHTML='<svg viewBox="0 0 480 155" width="100%" role="img" aria-label="Mean errors through each gap"><rect x="240" width="240" height="155" fill="#ddd"/>'+curves.map((a,i)=>'<polyline fill="none" stroke="'+['#167459','#205e98','#c86122'][i]+'" stroke-width="2" points="'+a.map((v,k)=>(15+30*k)+','+(150-144*v/m)).join(' ')+'"/>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Probe','Local forecast','Clean reading after delay'],e.inputs[d].map((x,i)=>[vec(x),F(e.local[d][i]),F(e.readings[d][i])]))+table(['Path','Context','Receiver forecast'],e.context.map((x,i)=>[K[i],vec(x),vec(e.priors[i])]))+table(['Sources','Upper prediction'],[[vec(e.x),vec(e.upper)]])
 $('pairs').innerHTML=table(['Model','Receiver message','Reading','Actual','Movement','Actual'],K.map((x,i)=>[x,F(e.msg[i][j]),F(e.pred[i][j][k]),F(e.truth[j][k]),F(e.device[i]),F(e.target)]))
 $('stats').innerHTML=table(['Model','Early readings','Late readings','Early movement','Late movement'],K.map((x,i)=>[x,...[0,1,2,3].map(j=>F(R.reduce((s,r)=>s+r.score[j%2][Math.floor(j/2)][i],0)/R.length))]))
}
for(const id of ['item','unit','sample','receiver','probe'])$(id).onchange=draw
draw()
