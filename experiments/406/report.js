const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['History','Instant','Products','Exact','Dials','Blind'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('mode',['Simultaneous','Timing']);options('item',R.map(r=>r.seed));options('world',['Probe','Motion']);options('sample',['First','513th','Last','Worst History','Sign changes'])
function draw(){
 const j=+$('mode').value,r=R[$('item').value].rows[j],e=r.examples[$('sample').value],b=e.sensors[$('world').value]
 $('info').textContent='Step '+e.t+' · current sign '+e.sign+' · sign at '+(e.t+32)+' is '+e.future+'. Signs are shown for evaluation.'
 $('bridge').innerHTML=table(['Third operation','Motion input','Predicted probe','Observed probe'],e.upper.map((v,i)=>[['History','Instant'][i],...v.map(vec)]))
 $('pairs').innerHTML=table(['Reader','Command and scaled products','Prediction','Target'],K.map((k,i)=>[k,vec(e.inputs[i]),F(e.pred[i]),F(e.target)]))
 $('ins').innerHTML=table(['Sensor','First input','Prediction','Reading'],b.x.map((x,i)=>[i+1,vec(x),vec(b.local[i]),vec(b.y[i])]))+table(['Sources','Predicted followers','Observed followers'],[[vec(b.z.slice(0,4)),vec(b.upper),vec(b.z.slice(4))]])
 const a=K.map((k,i)=>R.reduce((s,x)=>s+x.rows[j].score[i],0)/R.length)
 $('stats').innerHTML=table(['Model','Selected run','Mean','Relative mean'],K.map((k,i)=>[k,F(r.score[i]),F(a[i]),'<div style="height:12px;background:teal;width:'+100*a[i]/Math.max(...a)+'%"></div>']))
}
for(const id of ['item','sample','world','mode'])$(id).onchange=draw
draw()
