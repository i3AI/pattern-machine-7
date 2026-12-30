const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['motion','sound','diffusion'],K=['Loop','Observed','Pool','Message','Fast','Last'],F=x=>x.toFixed(4)
options('world',W);options('item',R.map(r=>r.seed));options('visit',['First','Second','Third','Return']);options('channel',[1,2,3,4,5,6,7,8])
options('metric',['Gaps · decision windows','Gaps · first 512','Gaps · second half','Gaps · full visit','Visible · first 512','Visible · second half','Visible · full visit'])
function draw(){
 const d=+$('world').value,A=R.map(r=>r[W[d]]),v=+$('visit').value,j=+$('channel').value
 const V=[0,1,2,0].map((i,t)=>(t+1)+' · '+W[(d+i)%3]),e=A[+$('item').value].examples[v]
 $('demo').textContent=V[v]+' · tick '+(e.t+1)+' after practice. Last two inputs in time order: '+e.input.map(x=>'['+x.map(F).join(', ')+']').join(' → ')
 $('pairs').innerHTML=table(['Method','Context mean','Mean square','Forecast','Actual'],K.map((k,i)=>[k,...(i<4?e.context[i].map(F):['—','—']),F(e.pred[i][j]),F(e.target[j])]))
 const mean=fn=>A.reduce((s,r)=>s+fn(r),0)/A.length
 const m=['','early','late','full','earlyVisible','lateVisible','fullVisible'][+$('metric').value]
 const D=K.map((k,i)=>V.map((_,t)=>mean(r=>r.visits[t][m||(t===3?'early':'late')][i])))
 const max=Math.max(...D.flat())
 $('stats').innerHTML=table(['Method',...V,'All visible'],K.map((k,i)=>[k,...D[i].map(x=>F(x)+'<div style="height:6px;background:#20786d;width:'+100*x/max+'%"></div>'),F(mean(r=>r.visible[i]))]))
 $('passes').innerHTML=table(['Method','Passes against Fast','Loop passes against this method'],K.slice(0,4).map((k,i)=>[k,A.filter(r=>r.passes[k.toLowerCase()]).length,i?A.filter(r=>r.loopAgainst[k.toLowerCase()]).length:'—']))
}
for(const id of ['world','item','visit','channel','metric'])$(id).onchange=draw
draw()
