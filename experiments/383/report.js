const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Belief','Fresh','Joint','States'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('port',['Panel','Sound'])
options('motor',['Motor A','Motor B','Independent device','Before reading'])
options('sample',R[0].ports[0].examples.map((e,i)=>e.b+' · '+['first','fourth','worst A'][i%3]))
function draw(){
 const h=+$('port').value,d=+$('motor').value,e=R[+$('item').value].ports[h].examples[+$('sample').value]
 $('demo').textContent='Batch '+e.b+' · Trial '+e.k+' · Observed reading '+F(e.observed)+' · Motor command '+F(e.cmd)
 $('chart').innerHTML=e.prob.map((p,i)=>'<div style="display:grid;grid-template-columns:30px 1fr;align-items:center;margin:6px">#'+(i+1)+'<div style="background:#edf0ef"><div style="height:7px;background:#c85c14;width:'+100*e.prior[i]+'%"></div><div style="height:7px;background:#147154;width:'+100*p+'%"></div></div></div>').join('')
 $('inputs').innerHTML=table(['Readings','Action','Query','Average model'],[[vec(e.sensor),vec(e.action),vec(e.test),F(e.base)]])+table(['Strengths','Predicted reading','Prior','Updated'],e.centers.map((x,i)=>[vec(x),F(e.forecasts[i]),F(e.prior[i]),F(e.prob[i])]))
 $('pairs').innerHTML=table(['Model','Prediction','Target','Squared error'],K.map((k,j)=>{const p=d===3?e.pre[j]:e.pred[j][d],t=d===3?e.observed:e.truth[d];return [k,F(p),F(t),F((p-t)**2)]}))
 $('stats').innerHTML=table(['Model','Early A','Late A','Late B','Independent','Before reading'],K.map((label,i)=>[label,...[0,1,2,3,4].map(j=>F(R.reduce((s,a)=>s+(j?a.ports[h].score[i][j-1]:a.ports[h].before[i]),0)/R.length))]))
}
for(const id of ['item','port','motor','sample'])$(id).onchange=draw
draw()
