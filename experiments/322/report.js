const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['motion','sound','diffusion'],N=['Mix','Self','Wide','Last'],K=['Upper','Raw','Flat','Roll','Last'],F=x=>x.toFixed(4)
options('world',W);options('item',R.map(r=>r.seed));options('visit',[1,2,3,'Return']);options('sample',['First scored','Largest Upper regret']);options('site',[1,2,3,4,5,6,7,8]);options('metric',['One-tick error','Four-tick error','Regret'])
function draw(){
 const d=+$('world').value,A=R.map(r=>r[W[d]]),v=+$('visit').value,e=A[+$('item').value].examples[2*v+(+$('sample').value)],j=+$('site').value,vis=[0,1,2,0].map((k,i)=>(i+1)+' · '+W[(d+k)%3])
 const dot=x=>x.reduce((s,y,i)=>s+y*e.goal[i],0)
 $('demo').textContent=vis[v]+', tick '+e.tick+'. Actual scores were '+F(dot(e.near))+' at one tick and '+F(dot(e.far))+' at four. Green indicates positive numbers, orange negative.'
 const cells=x=>x.map(y=>'<span style="padding:3px;background:rgba('+(y<0?'223,134,55':'54,165,157')+','+Math.abs(y)*.65+')">'+y.toFixed(2)+'</span>')
 $('grid').innerHTML=table(['Channel',1,2,3,4,5,6,7,8],[...e.x.map((x,i)=>['Input '+(i+1-e.x.length),...cells(x)]),['Earlier message',...cells(e.prior)],['Latest message',...cells(e.pred[0])],['Goal',...cells(e.goal)]])
 $('pairs').innerHTML=table(['Forecast','Prediction','Actual'],[...N.map((k,i)=>[k+' +1',F(e.pred[i][j]),F(e.near[j])]),...['Upper Self','Upper Wide','Raw Self','Raw Wide'].map((k,i)=>[k+' +4',F(e.pred[11+i][j]),F(e.far[j])])])+table(['Method','Prediction +4','Actual +4','Time chosen','Regret'],K.map((k,i)=>[k,F(e.pred[i+4][j]),F(e.far[j]),e.choice[i]?4:1,F(e.regret[i])]))
 const w=['near','far','regret'][+$('metric').value]
 $('stats').innerHTML=table(['Method',...vis],(w==='near'?N:K).map((k,i)=>[k,...vis.map((_,b)=>(A.reduce((s,r)=>s+r.visits[b][w][i],0)/A.length).toFixed(5))]))
}
for(const id of ['item','visit','sample','site','metric'])$(id).onchange=draw
draw()
