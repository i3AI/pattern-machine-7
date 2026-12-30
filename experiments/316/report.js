const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Shared','Marked','Pooled','Private','Last'],F=x=>x.toFixed(4),L=['Copy left','Copy right','Keep','Negate'],V=['Motion','Sign','Return','Mixed','Expanded']
options('item',R.map(r=>r.seed));options('visit',V);options('window',['After tick four','First four ticks','All ticks'])
function sites(){options('site',Array.from({length:+$('visit').value===4?72:24},(_,i)=>i+1))}
function draw(){
 const r=R[+$('item').value],t=+$('visit').value,e=r.examples[t],j=+$('site').value,n=e.x.length,s=r.states[t]
 $('demo').textContent='Tick '+e.tick+' on this circle. Rule '+L[e.rule[j]]+'. Left, center and right inputs were '+[e.x[(j+n-1)%n],e.x[j],e.x[(j+1)%n]].map(F).join(', ')+'.'
 $('pairs').innerHTML=table(['Method','Prediction','Actual'],K.map((k,i)=>[k,F(e.pred[i][j]),F(e.target[j])]))
 $('grid').innerHTML=table(['Slot','Left','Center','Right','Closest rule'],s.weights.map(([a,b,c],i)=>{
 const d=[Math.hypot(a-.98,b,c),Math.hypot(a,b,c-.98),Math.hypot(a,b-.98,c),Math.hypot(a,b+.98,c)]
 return [i+1,...[a,b,c].map(y=>'<span style="padding:3px;background:rgba('+(y<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(y))*.65+')">'+F(y)+'</span>'),Math.min(...d)<=.2?L[d.indexOf(Math.min(...d))]:'—']}))+'<p>Skipped '+s.skipped+' of '+s.total+' updates so far.</p>'
 const w=['late','early','full'][+$('window').value]
 $('stats').innerHTML=table(['Method',...V],K.map((k,i)=>[k,...Object.keys(r.windows).map(b=>(R.reduce((sum,v)=>sum+v.windows[b][w][i],0)/R.length).toFixed(5))]))
}
for(const id of ['item','window','site'])$(id).onchange=draw
$('visit').onchange=()=>{sites();draw()}
sites();draw()
