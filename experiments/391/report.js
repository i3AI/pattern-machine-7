const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Downward','Flat','Current','History','Wrong','Observed'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('sample',R[0].examples.map((e,i)=>e.b+' · '+['first','worst readings','worst movement'][i%3]))
options('receiver',[1,2,3,4]);options('probe',[1,2,3,4,5,6,7,8])
options('unit',Array.from({length:8},(_,i)=>(i<4?'Source ':'Receiver ')+(i%4+1)))
function draw(){
 const e=R[+$('item').value].examples[+$('sample').value],j=+$('receiver').value,k=+$('probe').value,d=+$('unit').value
 const a=[e.truth[j],e.pred[0][j],e.pred[2][j]],m=Math.max(...a.flat().map(Math.abs))
 $('demo').textContent='Batch '+e.b+' · Group '+e.k+' · Correct reading '+F(e.truth[j][k])+' · Movement command '+F(e.action)+' · Correct movement '+F(e.target)
 $('chart').innerHTML='<svg viewBox="0 0 500 145" width="100%" role="img" aria-label="Actual and predicted readings"><path d="M10 72H490" stroke="#aaa"/>'+a.map((z,i)=>'<polyline fill="none" stroke="'+['#172730','#13775b','#ca6018'][i]+'" stroke-width="2" points="'+z.map((v,t)=>(12+68*t)+','+(72-66*v/m)).join(' ')+'"/>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Probe','Local prediction','Reading'],e.inputs[d].map((x,i)=>[vec(x),F(e.local[d][i]),F(e.readings[d][i])]))+table(['Source inputs','Upper prediction','Actual messages'],[[vec(e.x),vec(e.upper),vec(e.msg[5])]])+table(['Context','Value'],[['Recent',vec(e.h)],['Old',vec(e.wrong)],['Full',vec(e.g)]])
 $('pairs').innerHTML=table(['Model','Receiver message','Reading','Actual','Movement','Actual'],K.map((x,i)=>[x,F(e.msg[i][j]),F(e.pred[i][j][k]),F(e.truth[j][k]),F(e.device[i]),F(e.target)]))
 $('stats').innerHTML=table(['Model','Reading error','Movement error'],K.map((x,i)=>[x,...[0,1].map(j=>F(R.reduce((s,r)=>s+r.score[j][i],0)/R.length))]))
}
for(const id of ['item','unit','sample','receiver','probe'])$(id).onchange=draw
draw()
