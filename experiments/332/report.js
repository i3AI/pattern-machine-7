const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Static','Sequence','Scale','Random','Private','Reset'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', '),W=['Signs','Phase']
options('item',R.map(r=>r.seed));options('visit',['First','Second','First returns','Second returns']);options('sample',['First tick','Highest early Static loss','Largest early Sequence gain over Static','First tick of last batch']);options('side',['Left','Right'])
function draw(){
 const r=R[+$('item').value],j=+$('side').value,v=+$('visit').value,e=r.examples[4*v+(+$('sample').value)]
 $('demo').textContent=W[r.order[v]]+' at tick '+(e.t+1)+'. Goal ['+vec(e.goal)+']. Effects of the positive button ['+vec(e.truth)+']. Region input ['+vec(e.x[j])+']. Static, Sequence and Random selected slots '+e.labels.map(x=>x+1).join(', ')+'. Static and Sequence opened slot 2 at ticks '+r.recruit.map(x=>x+1).join(', ')+'. Green shows positive readings and orange negative.'
 $('pairs').innerHTML=table(['Method','Predicted effects','Button','Regret'],K.map((k,i)=>[k,vec(e.pred[i]),e.pick[i],F(e.loss[i])]))
 const cells=a=>a.map(x=>'<span style="padding:3px;background:rgba('+(x<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(x))*.58+')">'+x.toFixed(2)+'</span>')
 $('inputs').innerHTML=table(['Next reading','Message',1,2,3,4,5,6,7,8],[...K.map((k,i)=>[k,vec(e.msg[i][j]),...cells(e.near[i][j])]),['Actual','—',...cells(e.actual[j])]])
 $('stats').innerHTML=table(['Method','Early regret','Late regret','Early sensor error','Late sensor error'],K.map((k,i)=>[k,...[0,1].flatMap(h=>[0,1].map(b=>F(R.reduce((s,t)=>s+t.windows[v][b][h][i],0)/R.length)))]))
}
for(const id of ['item','visit','sample','side'])$(id).onchange=draw
draw()
