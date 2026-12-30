const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Shared','Fair','Separate','Fixed','Full'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', '),avg=f=>R.reduce((s,a)=>s+f(a),0)/R.length,move=k=>k?(k-1)*45+'°':'Coast',tags=['Near','Far','Sound','A','A shift','B','B shift'],domains=['Flight','Sound','Panels']
options('item',R.map(r=>r.seed));options('task',['Flight · next','Flight · landing','Sound','Panel A','Panel A shifted','Panel B','Panel B shifted']);options('sample',['First','Worst Shared','Largest gain from Fair'])
function draw(){
 const j=+$('task').value,r=R[+$('item').value],e=r.examples[3*j+(+$('sample').value)],key=tags[j]
 $('demo').textContent='Order · '+r.order.map(i=>domains[i]).join(' → ')+'. Action ['+vec(e.action)+']. Correct output ['+vec(e.truth)+'].'+(j===1?' Target ['+vec(e.goal)+']. The last column shows each reader’s choice across all nine pushes.':'')
 $('pairs').innerHTML=table(['Method','Prediction','Squared error',...(j===1?['Chosen push and realized cost']:[])],K.map((k,i)=>[k,vec(e.pred[i]),F(e.loss[i]),...(j===1?[move(e.choice[i])+' · '+F(e.decision[i])]:[])]))
 $('inputs').innerHTML=table(['Port or message','Values'],[['First',vec(e.x)],['Second',vec(e.other)],...e.codes.map((a,i)=>[K[i],vec(a)]),['Full','All 45 products of first port and action, including constants']])
 $('curve').innerHTML=table(['Method',...r.order.map(i=>'After '+domains[i])],K.map((k,i)=>[k,...r.stages.map(s=>s.scores[key]?F(s.scores[key][i]):'—')]))
 const means=K.map((k,i)=>avg(a=>a.final[j][i])),max=Math.max(...means)
 $('stats').innerHTML=table(['Method','First measured','Final','Landing cost'],K.map((k,i)=>[k,F(avg(a=>a.initial[j][i])),F(means[i])+'<div style="height:7px;background:#11867e;width:'+160*means[i]/max+'px"></div>',F(avg(a=>a.stages[2].cost[i]))]))
}
for(const id of ['item','sample','task'])$(id).onchange=draw
draw()
