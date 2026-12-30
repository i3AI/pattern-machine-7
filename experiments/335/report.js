const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Sequence','Static','One','Private','Direction'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('sample',['First late switch','Four ticks later','Largest late Sequence loss','Largest gain over Static']);options('side',['Left','Right']);options('order',['Original','Reverse earlier four']);options('period',['First half','Second half','Just after switches']);$('period').value='1'
function draw(){
 const r=R[+$('item').value],e=r.examples[+$('sample').value],j=+$('side').value,rev=+$('order').value,v=+$('period').value
 $('demo').textContent='Tick '+(e.t+1)+'. True context '+(1+e.context)+'. Goal ['+vec(e.goal)+']. Effects of the positive button ['+e.truth.join(', ')+']. Green indicates positive readings, orange negative. The present stays fixed.'
 const cell=x=>'<span style="background:rgba('+(x<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(x))*.65+');padding:3px">'+x.toFixed(2)+'</span>'
 const ix=rev?[3,2,1,0,4]:[0,1,2,3,4]
 $('history').innerHTML=table(['Time',1,2,3,4,5,6,7,8],ix.map((i,k)=>[k===4?'Now':k-4,...e.x[j][i].map(cell)]))
 $('change').textContent='Sequence selects slot '+(1+(rev?e.reverse:e.labels[0]))+' with this order. Only the slot decision was retested. Forecasts below use the original observations.'
 $('pairs').innerHTML=table(['Method','Original slot','Predicted effects','Button','Regret'],K.map((k,i)=>[k,e.labels[i]+1,vec(e.pred[i]),e.pick[i],F(e.loss[i])]))
 $('inputs').innerHTML=table(['Next readings','Message',1,2,3,4,5,6,7,8],[...K.map((k,i)=>[k,vec(e.msg[i][j]),...e.near[i][j].map(cell)]),['Actual','—',...e.actual[j].map(cell)]])
 $('stats').innerHTML=table(['Method','Regret','Sensor error','Slot accuracy'],K.map((k,i)=>[k,...[0,1,2].map(h=>{let x=R.reduce((s,t)=>s+t.windows[v][h][i],0)/R.length;return h===2?(100*x).toFixed(2)+'%':F(x)})]))
}
for(const id of ['item','sample','side','order','period'])$(id).onchange=draw
draw()
