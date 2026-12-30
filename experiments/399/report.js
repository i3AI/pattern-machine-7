const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Future','Persistent','Broken','Raw','Blind','Known'],F=x=>x.toFixed(4),vec=a=>a.flat(3).map(F).join(', ')
options('item',R.map(r=>r.seed));options('world',['Probes','Motion']);options('sample',['First','129th','Last','Worst Future'])
function draw(){
 const j=+$('world').value,r=R[$('item').value].rows[j],e=r.examples[$('sample').value]
 $('info').textContent='At step '+e.t+' predict the response at '+(e.t+4)
 $('pairs').innerHTML=table(['Reader','Command and input products','Prediction','Target'],K.map((k,i)=>[k,vec(e.inputs[i]),F(e.pred[i]),F(e.target)]))
 $('ins').innerHTML=table(['Sensor','First input','Future','Persistent','Observed'],e.x.map((x,i)=>[i+1,vec(x[0]),vec(e.local[0][i][0]),vec(e.local[1][i][0]),vec(e.y[i][0])]))+table(['Upper','Sources','Predicted followers','Observed'],e.upper.map((x,i)=>[K[i],vec(e.z[i%2].slice(0,4)),vec(x),vec(e.z[i%2].slice(4))]))
 const a=K.map((k,i)=>R.reduce((s,x)=>s+x.rows[j].score[i],0)/R.length)
 $('stats').innerHTML=table(['Model','Mean','Relative error'],K.map((k,i)=>[k,F(a[i]),'<div style="height:12px;background:teal;width:'+100*a[i]/Math.max(...a)+'%"></div>']))
}
for(const id of ['item','sample','world'])$(id).onchange=draw
draw()
