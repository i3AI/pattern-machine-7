const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Validate','Clock','Slow','Immediate','Marked','Pooled','Private','Last'],F=x=>x.toFixed(4),L=['Copy left','Copy right','Keep','Negate','Other'],V=['Motion','Sign','Return','Mixed','Expanded']
options('item',R.map(r=>r.seed));options('visit',V);options('model',K.slice(0,4));options('window',['After tick four','First four ticks','All ticks'])
function sites(){options('site',Array.from({length:+$('visit').value===4?72:24},(_,i)=>i+1))}
function rule([a,b,c]){
 const d=[Math.hypot(a-.98,b,c),Math.hypot(a,b,c-.98),Math.hypot(a,b-.98,c),Math.hypot(a,b+.98,c)]
 return Math.min(...d)<=.2?d.indexOf(Math.min(...d)):4
}
function draw(){
 const r=R[+$('item').value],t=+$('visit').value,e=r.examples[t],j=+$('site').value,n=e.x.length,m=+$('model').value
 $('demo').textContent='Tick '+e.tick+' on this circle. Rule '+L[e.rule[j]]+'. Left, center and right inputs were '+[e.x[(j+n-1)%n],e.x[j],e.x[(j+1)%n]].map(F).join(', ')+'.'
 $('pairs').innerHTML=table(['Method','Prediction','Actual'],K.map((k,i)=>[k,F(e.pred[i][j]),F(e.target[j])]))
 const colors=['#007e70','#bf7019','#735aba','#335d92','#777']
 $('grid').innerHTML=L.map((l,i)=>'<span style="color:'+colors[i]+'">■</span> '+l).join(' · ')+table([K[m],1,2,3,4,5,6,7,8],r.states.map((s,i)=>[V[i],...Array.from({length:8},(_,a)=>'<div style="height:16px;border:1px solid #ccc;background:'+(s.weights[m][a]?colors[rule(s.weights[m][a])]:'transparent')+'"></div>')]))
 $('weights').innerHTML=table([V[t]+' slot','Left','Center','Right','Rule'],r.states[t].weights[m].map((x,i)=>[i+1,...x.map(F),L[rule(x)]]))
 const w=['late','early','full'][+$('window').value]
 $('stats').innerHTML=table(['Method',...V],K.map((k,i)=>[k,...Object.keys(r.windows).map(b=>(R.reduce((sum,v)=>sum+v.windows[b][w][i],0)/R.length).toFixed(5))]))
}
for(const id of ['item','window','site','model'])$(id).onchange=draw
$('visit').onchange=()=>{sites();draw()}
sites();draw()
