const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Learned','Known','Geometry','Static','Flat','Blind','Truth'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('sample',R[0].examples.map((e,i)=>Math.floor(e.t/64)+(i%2?' · worst in batch':' · first')))
options('unit',Array.from({length:8},(_,i)=>(i<4?'Source ':'Follower ')+(i%4+1)))
options('layer',K.slice(0,5))
function draw(){
 const e=R[+$('item').value].examples[+$('sample').value],j=+$('unit').value,d=+$('layer').value,x=e.inputs[d],n=x.length/2
 $('demo').textContent='Frame transition '+e.t+' · Command '+F(e.cmd)+' · Actual movement '+F(e.truth)
 $('chart').innerHTML='<svg viewBox="0 0 260 190" style="width:100%;max-height:230px" role="img" aria-label="Two successive light measurements"><path d="M20 95H240M130 5V185" stroke="#999"/>'+[e.before[j],e.now[j]].map(([a,b],i)=>'<line x1="130" y1="95" x2="'+(130+60*a)+'" y2="'+(95-60*b)+'" stroke="'+(i?'#127450':'#c76a12')+'" stroke-width="4" stroke-linecap="round"/>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Layer','Input','Prediction','Target'],[['Local',vec(e.before[j]),vec(e.localpred[j]),vec(e.now[j])],[K[d],vec(x.slice(0,n)),vec(e.upperpred[d]),vec(x.slice(n))]])
 $('pairs').innerHTML=table(['Reader','Signal','Prediction','Target','Squared error'],K.map((k,i)=>[k,e.codes[i]===null?'None':F(e.codes[i]),F(e.pred[i]),F(e.truth),F((e.pred[i]-e.truth)**2)]))
 $('stats').innerHTML=table(['Method','Familiar','Changed'],K.map((k,i)=>[k,...[0,1].map(j=>F(R.reduce((s,a)=>s+a.score[j][i],0)/R.length))]))
}
for(const id of ['item','unit','sample','layer'])$(id).onchange=draw
draw()
