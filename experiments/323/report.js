const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['motion','sound','diffusion'],K=['Factor','Full','Signal','Prior','Wrong'],F=x=>x.toFixed(4)
options('world',W);options('item',R.map(r=>r.seed));options('visit',[1,2,3,'Return']);options('model',['Upper','Flat']);options('sample',['First scored','Largest Upper gain','Largest Upper loss'])
function draw(){
 const d=+$('world').value,A=R.map(r=>r[W[d]]),v=+$('visit').value,e=A[+$('item').value].examples[3*v+(+$('sample').value)],m=+$('model').value,vis=[0,1,2,0].map((k,i)=>(i+1)+' · '+W[(d+k)%3])
 $('demo').textContent=vis[v]+', forecast at tick '+e.tick+'. Channel '+(e.j+1)+' reported '+F(e.reading)+' four ticks later. Its column is excluded from scoring. Green indicates positive values, orange negative.'
 const cells=x=>x.map(y=>'<span style="padding:3px;background:rgba('+(y<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(y))*.65+')">'+y.toFixed(2)+'</span>')
 $('inputs').innerHTML=table(['Channel',1,2,3,4,5,6,7,8],[['Previous input',...cells(e.previous)],['Current input',...cells(e.x)],['Previous message',...cells(e.priorMessage)],['Latest message',...cells(e.message)]])
 $('pairs').innerHTML=table(['Method',...e.actual.map((_,i)=>i===e.j?'Shown':i+1),'Error'],[...K.map((k,i)=>[k,...cells(e.pred[m][i]),F(e.loss[m][i])]),['Actual',...cells(e.actual),'—']])
 const avg=(b,i)=>A.reduce((s,r)=>s+r.windows[b][m][i],0)/A.length
 $('stats').innerHTML=table(['Method',...vis,'Average'],K.map((k,i)=>{const x=vis.map((_,b)=>avg(b,i));return [k,...x.map(y=>y.toFixed(5)),(x.reduce((a,b)=>a+b)/4).toFixed(5)]}))
}
for(const id of ['item','visit','sample','model','world'])$(id).onchange=draw
draw()
