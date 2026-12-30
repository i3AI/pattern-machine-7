const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Predictive','External','Cross','Variance','Random','Full'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('visit',['Original','Shift','Return']);options('sample',['First','Highest Predictive 4 loss','Largest gain over External 4']);options('width',[4,2])
function draw(){
 const r=R[+$('item').value],v=+$('visit').value,e=r.examples[3*v+(+$('sample').value)],ix=[0,1,2,3,4,5].map(i=>i===5?10:i+(+$('width').value?0:5))
 $('demo').textContent='Tick '+(e.t+1)+'. Sensors ['+vec(e.x)+']. Goal weights ['+vec(e.goal)+']. True effects for +1 ['+e.sign.join(', ')+'] at delays '+r.lag.join(' and ')+'. The opposite button reverses both effects.'
 const bar=x=>'<span style="padding:4px;background:rgba('+(x<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(x))*.65+')">'+F(x)+'</span>'
 $('pairs').innerHTML=table(['Model','Gauge 1','Gauge 2','Button','Regret','Estimated delays'],ix.map((i,j)=>{const p=e.pairs[i];return [K[j],...p[1].map(bar),p[2],F(p[3]),r.delay[i].join(', ')]}))
 $('detail').innerHTML=table(['Model','Message','Next sensors','Next message','With full input','Actual next message'],[...ix.map((i,j)=>[K[j],...[0,4,5,6,7].map(k=>vec(e.pairs[i][k]))]),['Actual','—',vec(e.actual),'—','—','—']])
 $('stats').innerHTML=table(['Model','Regret','Sensor error','Closure'],ix.map((i,j)=>[K[j],...[0,1,2].map(k=>F(R.reduce((s,t)=>s+t.windows[v][i][k],0)/R.length))]))
}
for(const id of ['item','visit','sample','width'])$(id).onchange=draw
draw()
