const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Messages','Decoded','Dials','Present','Wrong','Blind'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('world',['Probe','Motion']);options('sample',['First','513th','Last','Worst Messages','Delay mistake'])
function draw(){
 const r=R[$('item').value],e=r.examples[$('sample').value],b=e.sensors[$('world').value]
 $('info').textContent='Step '+e.t+' · true switch '+e.sign+' · 32 steps later '+e.future
 $('bridge').innerHTML=table(['Method','Short prediction','Long prediction','Observed','Errors short, long','Choice'],e.pairs.map(([x,y],i)=>[K[i],vec(x[0]),vec(x[1]),vec(y),vec(e.costs[i]),e.chosen[i]]))
 $('pairs').innerHTML=table(['Reader','Command and product','Prediction','Target'],K.map((k,i)=>[k,vec(e.inputs[i]),F(e.pred[i]),F(e.target)]))
 $('extra').innerHTML=table(['Fit','Actual input','Output','Target'],[0,1].flatMap(i=>[['Messages',vec(e.z[i]),vec(e.pairs[0][0][i]),vec(e.observed)],['Wrong',vec(e.late[i]),vec(e.pairs[4][0][i]),vec(e.observed)],['Motion dial',vec(e.z[i]),vec(e.pairs[1][0][i]),vec(e.motionTruth[i])]]).concat([['Probe dial',vec(e.observed),vec(e.pairs[1][1]),F(e.probeTruth)]]))
 $('ins').innerHTML=table(['Sensor','First input','Prediction','Reading'],b.x.map((x,i)=>[i+1,vec(x),vec(b.local[i]),vec(b.y[i])]))+table(['Sources','Predicted followers','Observed followers'],[[vec(b.z.slice(0,4)),vec(b.upper),vec(b.z.slice(4))]])
 $('stats').innerHTML=table(['Method','Forecast error','Accuracy','Correct share'],K.map((k,i)=>{const a=i<5?R.reduce((s,x)=>s+x.accuracy[i],0)/R.length:0;return [k,F(R.reduce((s,x)=>s+x.score[i],0)/R.length),i<5?F(a):'—','<div style="height:12px;background:teal;width:'+100*a+'%"></div>']}))
}
for(const id of ['item','sample','world'])$(id).onchange=draw
draw()
