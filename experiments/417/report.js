const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Peer','Shift','P','F','Mean'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('item',R.map((r,i)=>i+1));options('world',['Motion','Probes']);options('task',['Current dials','Local signals']);options('sample',['First','513th','Later','Last'])
function draw(){
 const j=+$('world').value,r=R[$('item').value].rows[j],e=r.examples[$('sample').value],local=+$('task').value
 $('pairs').innerHTML=table(['Seed '+r.seed+' · step '+e.t,'Dial values'],[e.taskTruth,...e.taskPred].map((x,i)=>[i?K[i-1]:'Actual',v(x)]))
 $('local').innerHTML=table([j?'Strengths':'Speeds','Sources','Followers'],[e.localTruth,...e.localPred].map((x,i)=>[i?K[i-1]:'Actual',v(x.slice(0,4)),v(x.slice(4))]))
 $('ins').innerHTML=table(['Sensor','Input','Predicted','Actual','Private values','Peer weights','Shift weights'],e.x.map((x,i)=>[i+1,v(x),v(e.pred[i]),v(e.y[i]),v(e.private[i]),v(e.maps[0][i]),v(e.maps[1][i])]))+table(['Upper','Sources','Predicted','Observed'],e.messages.map((x,i)=>[K[i],v(x.slice(0,4)),v(e.upper[i]),v(x.slice(4))]))+table(['Reader','Inputs'],[...e.taskInputs,...e.localInputs].map((x,i)=>[(i<5?'Dial ':'Local ')+K[i%5],v(x)]))
 function value(row,i){const a=row.score[i];return local?a[0]:a.slice(1).reduce((s,x)=>s+x,0)/(a.length-1)}
 const a=K.map((k,i)=>R.reduce((s,x)=>s+value(x.rows[j],i),0)/R.length)
 $('stats').innerHTML=table(['Method','Selected run','Mean','Relative error'],K.map((k,i)=>[k,F(value(r,i)),F(a[i]),'<div style="height:10px;background:teal;width:'+100*a[i]/Math.max(...a)+'%"></div>']))
}
for(const id of ['item','sample','task','world'])$(id).onchange=draw
draw()
