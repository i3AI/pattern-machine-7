const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['motion','sound','diffusion'],K=['Recent','Sample','Fixed','Fast','Last'],F=x=>x.toFixed(4)
options('world',W);options('item',R.map(r=>r.seed));options('visit',['First','Second','Third','Return']);options('channel',[1,2,3,4,5,6,7,8])
options('metric',['Gaps · first 512','Gaps · second half','Gaps · full visit','Visible · first 512','Visible · second half','Visible · full visit'])
function draw(){
 const d=+$('world').value,A=R.map(r=>r[W[d]]),v=+$('visit').value,j=+$('channel').value
 const V=[0,1,2,0].map((i,t)=>(t+1)+' · '+W[(d+i)%3]),e=A[+$('item').value].examples[v]
 $('demo').textContent=V[v]+' · tick '+(e.t+1)+' after practice. Last two input vectors, in time order: '+e.input.map(x=>'['+x.map(F).join(', ')+']').join(' → ')
 $('pairs').innerHTML=table(['Method','Local','Memory','Memory weight','Forecast','Actual'],K.map((k,i)=>[k,i<4?F(e.local[i][j]):'—',i<3?F(e.memory[i][j]):'—',i<3?F(e.weight[i][j]):'—',F(e.pred[i][j]),F(e.target[j])]))
 const mean=fn=>A.reduce((s,r)=>s+fn(r),0)/A.length
 $('memory').innerHTML=table(['Memory','Stored by visit',...V.slice(0,3),'First visit matches'],K.slice(0,3).map((k,i)=>{
 const a=[0,1,2].map(h=>mean(r=>r.stored[i][h]))
 return [k,'<div style="display:flex;width:160px">'+a.map((x,t)=>'<span style="height:18px;background:'+['#17786f','#d98637','#7472ac'][t]+';width:'+x/2.56+'%"></span>').join('')+'</div>',...a.map(x=>x.toFixed(1)),(100*mean(r=>r.hits[i])).toFixed(1)+'%']}))
 const m=['early','late','full','earlyVisible','lateVisible','fullVisible'][+$('metric').value]
 $('stats').innerHTML=table(['Method',...V],K.map((k,i)=>[k,...V.map((_,t)=>F(mean(r=>r.visits[t][m][i])))]))
}
for(const id of ['world','item','visit','channel','metric'])$(id).onchange=draw
draw()
