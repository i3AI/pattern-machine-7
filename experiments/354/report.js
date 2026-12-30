const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Relay','Wide','Scramble','Random','Direct','Tensor','Known'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('budget',[128,1024]);options('split',['Familiar','Both high']);options('sample',['First','Worst Relay error','Largest gain over Tensor']);$('split').value='1'
function draw(){
 const i=+$('budget').value,j=+$('split').value,e=R[+$('item').value].periods[i].examples[3*j+(+$('sample').value)]
 $('demo').textContent='Example '+(e.t+1)+'. Forces ['+vec(e.force)+']. Final target ['+vec(e.truth)+'].'
 $('pairs').innerHTML=table(['Model','Forecast','Final meter','Squared distance'],K.map((k,h)=>[k,vec(e.pred[h]),vec(e.truth),F(e.loss[h])]))
 $('inputs').innerHTML=table(['Observation or prediction','Values'],[['First readings',e.x],['Second readings',e.z],['Learned first forecast',e.local[0]],['Random first forecast',e.local[1]],['First meter for both',e.meter],['Scrambled input',e.swap],['Exact first response',e.known[0]],['Second gains',e.known[1]]].map(([k,v])=>[k,vec(v)]))
 $('stats').innerHTML=table(['Method','Familiar','Both high'],K.map((k,h)=>[k,...[0,1].map(t=>{const a=R.reduce((s,r)=>s+r.periods[i].score[t][h],0)/R.length;return F(a)+'<div style="background:#11867e;height:7px;width:'+a*40+'px"></div>'})]))
}
for(const id of ['item','budget','split','sample'])$(id).onchange=draw
draw()
