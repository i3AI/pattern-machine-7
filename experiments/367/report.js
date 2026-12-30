const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,F=x=>x.toFixed(5),vec=a=>a.map(F).join(', '),avg=f=>R.reduce((s,a)=>s+f(a),0)/R.length
options('item',R.map(r=>r.seed));options('task',['Near · tick 1','Far · tick 8','Sound','A','A shifted','B','B shifted','New · tick 4','New · room','New · panel']);options('sample',['First','Worst Selected']);$('task').value='9'
function draw(){
 const j=+$('task').value,r=R[+$('item').value],e=r.examples[j][+$('sample').value],old=j<7,key=old?'old':'new',h=old?j:j-7,K=old?['Selected','Given','Random','Separate']:['Selected','Given','Random','All','Scratch','Independent']
 $('demo').textContent='Selected groups · '+r.groups[0].map(a=>a.join(' + ')).join(' / ')+(old?'':'. New reader uses '+r.routes[h][0].map(i=>r.groups[0][i].join(' + ')).join(' and '))+'. Action ['+vec(e.action)+'].'
 $('pairs').innerHTML=table(['Method','Forecast','Correct answer','Squared error'],K.map((k,i)=>[k,vec(e.pred[i]),vec(e.truth),F(e.loss[i])]))
 $('inputs').innerHTML=table(['Input','Values'],[['First port',vec(e.x)],['Second port',vec(e.other)],...K.map((k,i)=>[k,vec(e.codes[i])])])
 const means=K.map((k,i)=>avg(a=>a[key][h][i])),max=Math.max(...means)
 $('stats').innerHTML=table(['Method','Mean error'],K.map((k,i)=>[k,F(means[i])+'<div style="height:7px;background:#11867e;width:'+160*means[i]/max+'px"></div>']))
}
for(const id of ['item','sample','task'])$(id).onchange=draw
draw()
