const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Command','Reciprocal','Frozen','Shuffled','Recent','Local','Ideal','Window'],F=x=>x.toFixed(3),times=['Before','Mix · 0','Mix · 64','Mix · 256','Mix · 2,047','Return · 0','Return · 64','Return · 1,024']
options('seed',R.map(r=>r.seed));options('time',times);$('time').value='3';options('sample',['First','Second','Third','Largest extra error vs Command']);options('ch',[1,2,3,4,5,6,7,8])
const cmd=a=>S.commands[a].map((v,i)=>v?(v>0?'+':'−')+(i+1):'').filter(Boolean).join(' ')
function draw(){
 const t=+$('time').value,j=+$('ch').value,r=R[$('seed').value],o=r.online[t],e=r.rows[t].samples[$('sample').value]
 $('online').innerHTML='<p>Before transition '+o.i+' · '+o.input.map(v=>v?F(v):'?').join(' / ')+'<br>Command · '+o.action.join(' / ')+'<br>Answer for sensor '+(j+1)+' · '+(o.visible[j]?F(o.truth[j]):'hidden from learning and scoring')+'</p>'+table(['Model','Forecast','Teaching signal'],K.slice(0,5).map((k,i)=>[k,F(o.pred[i][j]),o.teach[i].map(F).join(' / ')]))
 $('io').innerHTML='<p>Input · '+e.x.map(v=>v?F(v):'?').join(' / ')+'<br>Goal · '+e.goal.map(F).join(' / ')+'</p>'+table(['Model','Motors','Predicted','Actual','Error'],K.slice(0,5).map((k,i)=>[k,cmd(e.chosen[i]),F(e.forecast[i][j]),F(e.actual[i][j]),F(e.error[i])]))
 $('curve').innerHTML='<svg viewBox="0 0 680 255" role="img" aria-label="Command and Reciprocal scores across layout changes"><path d="M36 24V205H660" stroke="currentColor" fill="none"/>'+[0,40,80].map(v=>'<text x="5" y="'+(210-v*2)+'" fill="currentColor">'+v+'</text>').join('')+[0,1].map(i=>'<polyline stroke="'+['#bd591c','#13766a'][i]+'" fill="none" stroke-width="3" points="'+S.mean.map((v,l)=>(65+l*81)+','+(205-v[i]*2)).join(' ')+'"/>').join('')+times.map((v,i)=>'<text font-size="12" text-anchor="middle" x="'+(65+i*81)+'" y="230" fill="currentColor">'+v+'</text>').join('')+'</svg><p>Green · Reciprocal &nbsp; Orange · Command</p>'
 $('graph').innerHTML=table(['Model','Selected checkpoint','Two later checks','Sensor error during change'],K.map((k,i)=>[k,F(S.mean[t][i]),F(S.change[i]),i<5?F(S.mse[i]):'—']))
}
for(const id of ['seed','time','sample','ch'])$(id).onchange=draw
draw()
