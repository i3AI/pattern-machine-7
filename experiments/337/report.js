const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Live','Review','Queue','Both','Truth','Whole'],W=['A+','A−','B+','B−'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('sample',['Practice A+','Practice A−','Practice B+','Frozen first','Frozen largest Live loss','Frozen largest gain over Queue','Late B−','Return A+','Return A−','Return B+']);$('sample').value='3';options('side',['Left','Right']);options('period',['Frozen B−','Practice A+','Practice A−','Practice B+','First B−','Late B−','Return A+','Return A−','Return B+'])
function draw(){
 const r=R[+$('item').value],e=r.examples[+$('sample').value],j=+$('side').value,v=+$('period').value
 $('demo').textContent='Tick '+(e.t+1)+'. Actual '+W[e.pair]+', inferred '+W[e.label]+'. Goal ['+vec(e.goal)+']. Positive-button effects ['+e.truth.join(', ')+']. Region input ['+vec(e.x[j])+']. Green shows positive readings and orange negative.'
 const cell=x=>'<span style="background:rgba('+(x<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(x))*.65+');padding:3px">'+x.toFixed(2)+'</span>'
 $('pairs').innerHTML=table(['Method','Predicted effects','Button','Regret'],K.map((k,i)=>[k,vec(e.pred[i]),e.choice[i],F(e.loss[i])]))
 $('inputs').innerHTML=table(['Next readings','Message',1,2,3,4,5,6,7,8],[...K.map((k,i)=>[k,vec(e.msg[i][j]),...e.near[i][j].map(cell)]),['Actual','—',...e.actual[j].map(cell)]])
 $('counts').innerHTML=table(['Method','Incorrect B− labels before test','B− updates before test','Waiting at end'],K.map((k,i)=>[k,i===4?0:r.false[+(i===1||i===3)],r.pre[i],i===2||i===3?r.pending[i-2].reduce((s,x)=>s+x,0):0]))
 $('stats').innerHTML=table(['Method','Regret','Sensor error','All tests passed'],K.map((k,i)=>[k,...[0,1].map(h=>F(R.reduce((s,t)=>s+(v?t.windows[v-1]:t.frozen)[i][h],0)/R.length)),R.filter(t=>t.passes[i]).length+'/20']))
}
for(const id of ['item','sample','side','period'])$(id).onchange=draw
draw()
