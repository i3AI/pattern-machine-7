const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Downward','Flat','Current','Local','Wrong','Observed','Geometry'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('sample',R[0].examples.map((e,i)=>Math.floor(e.t/64)+' · '+['first','worst readings','worst movement'][i%3]))
options('unit',[1,2,3,4]);options('model',K)
function draw(){
 const e=R[+$('item').value].examples[+$('sample').value],d=+$('unit').value,k=+$('model').value
 const a=[e.prev[d+4],e.now[d+4],e.pred[k][d]],m=Math.max(1,...a.flat().map(Math.abs))
 $('demo').textContent='Transition '+e.t+' · Command '+F(e.cmd)+' · Actual movement '+F(e.target)+' · Forecast '+K[k]
 $('chart').innerHTML='<svg viewBox="0 0 300 190" style="width:100%;max-height:240px" role="img" aria-label="Predicted and actual light pairs"><path d="M35 95H265M150 5V185" stroke="#aaa"/>'+a.map(([x,y],i)=>'<line x1="150" y1="95" x2="'+(150+85*x/m)+'" y2="'+(95-85*y/m)+'" stroke="'+['#a8a8a8','#167455','#ce6218'][i]+'" stroke-width="'+(7-2*i)+'" stroke-linecap="round"/>').join('')+'</svg>'
 $('inputs').innerHTML=table(['Device','Previous','Local forecast','Actual'],e.prev.map((v,i)=>[(i<4?'Source ':'Follower ')+(i%4+1),vec(v),vec(e.local[i]),vec(e.now[i])]))+table(['Upper layer','Inputs','Prediction','Actual'],[e.z,e.area].map((v,i)=>[i?'Geometry':'Learned',vec(v.slice(0,4)),vec(e.upper[i]),vec(v.slice(4))]))+table(['Context','Value'],[['Live',F(e.context[0][0])],['Stale',F(e.old[0])],['Full',vec(e.context[0].slice(1))],['Geometry',F(e.context[1][0])]])
 $('pairs').innerHTML=table(['Model','Message','Forecast','Actual','Movement','Actual'],K.map((x,i)=>[x,F(e.msg[i][d]),vec(e.pred[i][d]),vec(e.now[d+4]),F(e.device[i]),F(e.target)]))
 $('stats').innerHTML=table(['Model','Familiar light','Changed light','Familiar movement','Changed movement'],K.map((x,i)=>[x,...[0,1,2,3].map(j=>F(R.reduce((s,r)=>s+r.score[j%2][Math.floor(j/2)][i],0)/R.length))]))
}
for(const id of ['item','unit','sample','model'])$(id).onchange=draw
draw()
