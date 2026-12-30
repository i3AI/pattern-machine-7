const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Delay','Delay unrelated','Routing','Routing unrelated'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('mode',K);options('world',['Motion 1','Motion 2','Motion 3','Delay probes','Routing probes','Unrelated probes']);options('shift',Array.from({length:10},(_,i)=>384*i))
function draw(){
 const r=R[$('item').value],j=+$('mode').value,c=r.rows[j],e=c.examples[$('shift').value],b=r.sensors[$('world').value]
 $('info').textContent='Absolute '+(c.absolute?'accepted':'rejected')+' · Challenged '+(c.accepted?'accepted':'rejected')+' · zero validation '+F(c.zero[0])+' · zero test '+F(c.zero[1])+' · final test '+F(c.accepted?c.scores[0][1]:c.zero[1])
 const mx=Math.max(...c.scores.map(v=>v[0]))
 $('plot').innerHTML=table(['Shift','Validation','Test','Relative validation error'],c.scores.map(([v,t],i)=>[i*384,F(v),F(t),'<div style="height:9px;background:'+(i?'teal':'#c65f23')+';width:'+100*v/mx+'%"></div>']))
 const k=e.err.indexOf(Math.min(...e.err))
 $('pairs').innerHTML=table(['Model','Motion input','Forecast','Target','Used before rejection'],j<2?[['Single '+e.first,vec(e.x),vec(e.y),vec(e.truth),e.single?'Yes':'No'],...e.z.map((x,i)=>['Pair '+e.lags[i],vec(x),vec(e.pair[i]),vec(e.truth),!e.single&&k===i?'Yes':'No'])]:[...e.x.map((x,i)=>['Bank '+(i+1),vec(x),vec(e.y[i]),vec(e.truth),k===i?'Yes':'No']),['Joint diagnostic',vec(e.x.flat()),vec(e.joint),vec(e.truth),'No']])
 $('ins').innerHTML=table(['Sensor','First input','Prediction','Reading'],b.x.map((x,i)=>[i+1,vec(x),vec(b.local[i]),vec(b.y[i])]))+table(['Sources','Predicted followers','Observed followers'],[[vec(b.z.slice(0,4)),vec(b.upper),vec(b.z.slice(4))]])
 $('stats').innerHTML=table(['Case','Absolute accepted','Challenged accepted','Final test error'],K.map((v,i)=>[v,...['absolute','accepted'].map(k=>R.filter(x=>x.rows[i][k]).length),F(R.reduce((s,x)=>s+(x.rows[i].accepted?x.rows[i].scores[0][1]:x.rows[i].zero[1]),0)/R.length)]))
}
for(const id of ['item','mode','shift','world'])$(id).onchange=draw
draw()
