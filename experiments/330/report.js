const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Adaptive','Frozen','Detached','Joint'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', '),W=['signs','phase']
options('world',W);options('item',R.map(r=>r.seed));options('period',[1,2,3,4]);options('sample',['First','Largest Adaptive loss','Largest gain over Frozen']);options('side',['Left','Right'])
function draw(){
 const d=+$('world').value,A=R.map(r=>r[W[d]]),r=A[+$('item').value],j=+$('side').value,v=+$('period').value,e=r.examples[3*v+(+$('sample').value)]
 $('demo').textContent='Tick '+(e.t+1)+'. Goal weights ['+vec(e.goal)+']. True positive-button effects ['+vec(e.truth)+'] at delays '+r.lag.join(' and ')+'. Selected region input ['+vec(e.x[j])+']. Green is positive and orange negative.'
 $('pairs').innerHTML=table(['Method','Predicted effects','Button','Regret'],K.map((k,i)=>[k,vec(e.pred[i]),e.pick[i],F(e.loss[i])]))
 const cells=a=>a.map(x=>'<span style="padding:3px;background:rgba('+(x<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(x))*.58+')">'+x.toFixed(2)+'</span>')
 $('inputs').innerHTML=table(['Next reading','Message or raw input',1,2,3,4,5,6,7,8],[...K.map((k,i)=>[k,vec(e.msg[i][j]),...cells(e.near[i][j])]),['Actual','—',...cells(e.actual[j])]])
 $('stats').innerHTML=table(['Method','Regret','Sensor error','Final passes'],K.map((k,i)=>[k,...[0,1].map(h=>F(A.reduce((s,r)=>s+r.windows[v][h][i],0)/A.length)),A.filter(r=>r.passes[i]).length+'/20']))
}
for(const id of ['item','period','sample','world','side'])$(id).onchange=draw
draw()
