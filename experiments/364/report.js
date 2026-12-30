const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Direct','Roll','Immediate','True'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', '),avg=f=>R.reduce((s,a)=>s+f(a),0)/R.length
options('item',R.map(r=>r.seed));options('method',K);options('sample',['First','Largest plan regret','Worst actual distance','Last'])
function draw(){
 const j=+$('method').value,e=R[+$('item').value].examples[j][+$('sample').value],move=k=>k?(k-1)*45+'°':'no push'
 $('demo').textContent='Reaching tick '+(e.step+1)+'. Target ['+vec(e.goal)+']. '+(j===2?'Only next move scored. ':'')+'First command '+move(Math.floor(e.plan/9))+', second '+move(e.plan%9)+'. Actual next position ['+vec(e.actual)+']. Plan regret '+F(e.cost-e.minimum)+'.'
 $('pairs').innerHTML=table(['Ticks ahead','Prediction','Exact if plan followed without noise'],[1,4,8].map((t,i)=>[t,e.pred[i]?vec(e.pred[i]):'No prediction',vec(e.truth[i])]))
 $('inputs').innerHTML=table(['Input','Coordinates'],[['Earlier reading',vec(e.history[0])],['Current reading',vec(e.history[1])],['True position for True',vec(e.x)],['Velocity for True',vec(e.v)]])
 $('stats').innerHTML=table(['Method','Tracking cost','Late success','Plan regret','Eight-step error'],K.map((k,i)=>[k,F(avg(r=>r.score[i][0])),(100*avg(r=>r.score[i][1])).toFixed(1)+'%',F(avg(r=>r.score[i][3])),i===2?'—':F(avg(r=>r.detail[i][2]))]))
 $('curve').innerHTML=Array.from({length:32},(_,i)=>{const a=avg(r=>r.curve[j][i]);return '<span title="Step '+(i+1)+' · '+F(a)+'" style="display:inline-block;background:#11867e;width:2.5%;margin-right:.4%;height:'+a*90+'px"></span>'}).join('')
}
for(const id of ['item','method','sample'])$(id).onchange=draw
draw()
