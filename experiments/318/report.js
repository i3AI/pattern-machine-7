const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Time','Space','Delay','Private','Marked'],F=x=>x.toFixed(4),V=['24 rare','24 common','72 rare','72 common']
options('item',R.map(r=>r.seed));options('visit',V);options('model',K.slice(0,3));options('window',['After tick four','First four ticks','All ticks'])
function draw(){
 const a=R[+$('item').value],e=a.examples[+$('visit').value],j=e.site,n=e.x.length
 $('demo').textContent='Tick '+e.tick+', site '+(j+1)+'. Rule '+['copy left','copy right','keep','negate'][e.rule[j]]+'. Left, center and right readings were '+[e.x[(j+n-1)%n],e.x[j],e.x[(j+1)%n]].map(F).join(', ')+'.'
 $('pairs').innerHTML=table(['Method','Prediction','Actual'],K.map((k,i)=>[k,F(e.pred[i][j]),F(e.target[j])]))
 $('grid').innerHTML=table(['Slot','Sites','Tick','Route','Left','Center','Right'],a.admissions[+$('model').value].map((q,i)=>[i+1,q.width,q.tick,q.source,...q.weights.map(y=>'<span style="padding:3px;background:rgba('+(y<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(y))*.65+')">'+F(y)+'</span>')]))
 const w=['late','early','full'][+$('window').value]
 $('stats').innerHTML=table(['Method',...V],K.map((k,i)=>[k,...Object.keys(a.windows).map(b=>(R.reduce((s,r)=>s+r.windows[b][w][i],0)/R.length).toFixed(5))]))
}
for(const id of ['item','visit','model','window'])$(id).onchange=draw
draw()
