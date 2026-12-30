const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Recursive','Grounded','Name','Local','True','Reset','Hold'],P=['Old','Early','Late','Return'],F=x=>x.toFixed(4),W=['routing','mixing']
options('world',W);options('item',R.map(r=>r.seed));options('visit',P);options('sample',['First','Largest Recursive error','Largest gain over Name'])
function draw(){
 const A=R.map(r=>r[W[+$('world').value]]),e=A[+$('item').value].examples[3*(+$('visit').value)+(+$('sample').value)]
 $('demo').textContent='Event '+(e.t+1)+', name '+e.name+'. Green shows positive outputs, orange negative. Color strength shows magnitude.'
 const cells=a=>a.map(x=>'<span style="padding:3px;background:rgba('+(x<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(x))*.65+')">'+F(x)+'</span>')
 $('inputs').innerHTML=table(['Current input','Out 1','Out 2','Out 3','Out 4'],e.x.map((x,i)=>[x.join(', '),...cells(e.y[i])]))
 $('panel').innerHTML=table(['Input channel',1,2,3,4],[e.panel,e.true].flatMap((a,j)=>a.map((x,i)=>[(j?'True ':'Fast ')+(i+1),...cells(x)])))
 $('query').textContent='Test input for the next device ['+e.query.map(F).join(', ')+']'
 $('pairs').innerHTML=table(['Prediction',1,2,3,4,'Error'],[...K.map((m,i)=>[m,...cells(e.pred[i]),F(e.error[i])]),['Actual',...cells(e.actual),'—']])
 $('stats').innerHTML=table(['Method',...P,'New'],K.map((m,i)=>{const a=P.map((_,j)=>A.reduce((s,r)=>s+r.windows[j][i],0)/A.length);return [m,...a.map(F),F((a[1]+a[2])/2)]}))
}
for(const id of ['item','visit','sample','world'])$(id).onchange=draw
draw()
