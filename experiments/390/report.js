const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Raw','Stored','Cumulative','Geometry','Known','Blind'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('sample',R[0].examples.map((e,i)=>Math.floor(e.t/64)+(i%2?' · worst in batch':' · first')))
options('unit',Array.from({length:8},(_,i)=>(i<4?'Source ':'Follower ')+(i%4+1)))
options('layer',K.slice(0,5))
function draw(){
 const e=R[+$('item').value].examples[+$('sample').value],j=+$('unit').value,d=+$('layer').value,x=e.inputs[d],n=x.length/2
 $('demo').textContent='Frame transition '+e.t+' · Command '+F(e.cmd)+' · Actual movement '+F(e.truth)
 const r=R[+$('item').value],curves=[0,1,2].map(k=>Array.from({length:96},(_,i)=>r.log.slice(64*i,64*i+64).reduce((s,row)=>s+(row[3+k]-row[1])**2,0)/64)),m=Math.max(...curves.flat())
 $('demo').textContent+=' · Chart maximum '+F(m)
 $('chart').innerHTML='<svg viewBox="0 0 576 160" width="100%" role="img" aria-label="Prediction error over time"><rect x="192" width="384" height="160" fill="#ddd"/><path d="M1 0V160M192 0V160M384 0V160" stroke="#777"/>'+['#13775b','#cd6018','#285989'].map((c,k)=>'<polyline fill="none" stroke="'+c+'" stroke-width="1.8" points="'+curves[k].map((t,i)=>6*i+','+(155-150*t/m)).join(' ')+'"/>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Layer','Input','Prediction','Target'],[['Local',vec(e.before[j]),vec(e.localpred[j]),vec(e.now[j])],[K[d],vec(x.slice(0,n)),vec(e.upperpred[d]),vec(x.slice(n))]])
 $('inputs').innerHTML+=table(['First transition','Last transition','Mean squared message difference'],r.checks.map(([a,b,c])=>[a,b,c.toFixed(7)]))
 $('pairs').innerHTML=table(['Reader','Signal','Prediction','Target','Squared error'],K.map((k,i)=>[k,e.codes[i]===null?'None':F(e.codes[i]),F(e.pred[i]),F(e.truth),F((e.pred[i]-e.truth)**2)]))
 $('stats').innerHTML=table(['Method','Familiar','Changed'],K.map((k,i)=>[k,...[0,1].map(j=>F(R.reduce((s,a)=>s+a.score[j][i],0)/R.length))]))
}
for(const id of ['item','unit','sample','layer'])$(id).onchange=draw
draw()
