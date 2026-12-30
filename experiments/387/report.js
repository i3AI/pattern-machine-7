const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Learned','Random','Supplied','All','Original','Blind'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('graph',K.slice(0,4))
options('item',R.map(r=>r.seed))
options('sample',R[0].examples.map((e,i)=>e.b+' · '+['first','worst A','worst B'][i%3]))
options('unit',Array.from({length:8},(_,i)=>'Device '+(i+1)))
options('task',['A · Dial','B · Background'])
function draw(){
 const r=R[+$('item').value],j=+$('unit').value,d=+$('task').value,e=r.examples[+$('sample').value]
 const edges=r.edges[+$('graph').value],cross=new Set(r.edges[2]),pos=i=>[170+122*Math.cos(i*Math.PI/4),150+122*Math.sin(i*Math.PI/4)]
 $('demo').textContent='Batch '+e.b+' · Group '+e.k+' · Device pairs across roles '+edges.filter(i=>cross.has(i)).length+' of '+edges.length
 $('chart').innerHTML='<svg viewBox="0 0 340 300" style="width:100%;max-height:340px" role="img" aria-label="Selected connections">'+edges.map(k=>{const [a,b]=r.pairs[k].map(pos);return '<line x1="'+a[0]+'" y1="'+a[1]+'" x2="'+b[0]+'" y2="'+b[1]+'" stroke="'+(cross.has(k)?'#117058':'#cf6417')+'" stroke-width="2"/>'}).join('')+r.order.map((v,i)=>'<g transform="translate('+pos(i).join(' ')+')"><circle r="17" fill="#143849"/><text y="4" fill="white" font-size="11" text-anchor="middle">'+(v<4?'S':'R')+(i+1)+'</text></g>').join('')+'</svg>'
 const u=r.order[j]
 $('inputs').innerHTML=table(['Probe','Prediction','Reading'],e.cmd[u].map((x,i)=>[vec(x),F(e.forecast[u][i]),F(e.obs[u][i])]))+table(['Source inputs','Prediction','Receiver target'],[[vec(e.local.slice(0,4)),vec(e.upper),vec(e.local.slice(4))]])
 $('pairs').innerHTML=table(['Reader','Prediction','Target','Squared error','Input including constant and push'],K.map((k,i)=>[k,F(e.pred[d][i]),F(e.truth[d]),F(e.loss[d][i]),vec(e.x[i])]))
 $('stats').innerHTML=table(['Model','Early A','Late A','Late B'],K.map((k,i)=>[k,...[0,1,2].map(j=>F(R.reduce((s,a)=>s+(j?a.late[j-1][i]:a.early[i]),0)/R.length))]))
}
for(const id of ['graph','item','unit','sample','task'])$(id).onchange=draw
draw()
