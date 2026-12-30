const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Blend','Cut','Equal','Timing','Pooled','Repeat'],W=['motion','sound','diffusion'],F=x=>x.toFixed(5)
options('world',W);options('item',R.map(r=>r.seed));options('visit',[1,2,3,'Return']);options('sample',['First gap tick','Largest Blend eight-tick error','Largest Blend gain over Cut at one tick']);options('horizon',['One tick','Eight ticks'])
function draw(){
 const d=+$('world').value,A=R.map(r=>r[W[d]]),v=+$('visit').value,e=A[+$('item').value].examples[v*3+(+$('sample').value)],h=+$('horizon').value
 $('demo').textContent='Tick '+(e.t+1)+' · '+W[(d+v)%3]+'. Green indicates positive and orange negative readings. The hidden input appears only for comparison. The lower table checks the forecast against the actual future reading.'
 const cells=a=>a.map(x=>'<span style="padding:3px;background:rgba('+(x<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(x))*.65+')">'+x.toFixed(2)+'</span>')
 const C=[1,2,3,4,5,6,7,8]
 $('inputs').innerHTML=table(['Filled input',...C],[...K.map((m,i)=>[m,...cells(e.input[i])]),['Hidden',...cells(e.current)]])
 $('pairs').innerHTML=table(['Forecast',...C,'Error'],[...K.map((m,i)=>[m,...cells(e.pred[i][h]),F(e.error[i][h])]),['Actual',...cells(e.actual[h]),'—']])
 $('stats').innerHTML=table(['Method','Gap · 1','Gap · 8','Visible · 1','Visible · 8'],K.map((m,i)=>[m,...[0,1].flatMap(g=>[0,1].map(j=>F(A.reduce((s,r)=>s+r.windows.reduce((a,b)=>a+b[g][i][j],0),0)/(4*A.length))))]))
}
for(const id of ['item','visit','sample','world','horizon'])$(id).onchange=draw
draw()
