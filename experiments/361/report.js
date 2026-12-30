const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Live','Locked','Adjacent','Fixed','TrueMotion','Known'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('world',['Predictable','Volatile']);options('phase',['First 16','Middle 16','Last 16 of turn','After turn']);options('sample',['First test track','Largest Live error']);$('phase').value='3';$('world').value='1'
function draw(){
 const j=+$('world').value,h=+$('phase').value,r=R[+$('item').value].conditions[j],e=r.examples[2*h+(+$('sample').value)]
 $('demo').textContent='Tick '+e.t+', track '+(e.lane+1)+'. Meter ['+vec(e.truth)+'].'
 $('pairs').innerHTML=table(['Method','Before observing','After correction','Corrected error'],K.map((k,i)=>[k,vec(e.prior[i]),vec(e.corrected[i]),F(e.loss[i][1])]))
 $('inputs').innerHTML=table(['Sensor','Values'],[['Previous',vec(e.previous)],['Current',vec(e.current)]])+table(['Method','Prediction','State'],K.map((k,i)=>[k,vec(e.internal[i]),vec(e.state[i])]))
 $('stats').innerHTML=table(['Method','Before','Corrected','Internal gap'],K.map((k,i)=>[k,...[0,1,2].map(t=>{const a=R.reduce((s,u)=>s+u.conditions[j].score[h][i][t],0)/R.length;return F(a)+(t===1?'<div style="height:7px;background:#11867e;width:'+a*60+'px"></div>':'')})]))
}
for(const id of ['item','sample','world','phase'])$(id).onchange=draw
draw()
