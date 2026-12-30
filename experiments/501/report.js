const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Support','Last','Forecast','Pool','Product','Sketch','Clock','Constant','Identity'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' ')
options('seed',R.map(r=>r.seed));options('order',['Ordered','Shuffled']);options('sample',['First late','Second late','Final','Largest loss vs Product']);options('phase',['Early','Late']);$('phase').value='1'
function draw(){
 const [k,j,b,p]=['seed','order','sample','phase'].map(id=>+$(id).value)
 const e=R[k].blocks[j].samples[b]
 $('io').innerHTML='<p>Step '+e.t+' · readings '+V(e.x)+'<br>Actual next readings · '+V(e.next)+'</p>'+table(['Fast model','Next forecast','Weight'],e.lower.map((v,i)=>[i+1,V(v),'<meter min="0" max="8" value="'+e.msg[0][i]+'"></meter> '+F(12.5*e.msg[0][i])+'%']))+'<p>Actual future averages · '+V(e.target)+'</p>'+table(['Slower learner','Input','Future forecast','Error'],K.map((v,i)=>[v,V(e.msg[i]),V(e.out[i]),e.err[i].toFixed(4)]))
 const fmt=x=>F(x[0])+' ['+F(x[1])+', '+F(x[2])+']'
 $('graph').innerHTML=table(['Method','Ordered error','Shuffled error','Ordered saving (%)','Shuffled saving (%)'],K.map((v,i)=>[v,...S.cost.map(a=>a[p][i].toFixed(5)),...[0,1].map(a=>i?fmt(S.effects[p][a][i]):'—')]))
}
for(const id of ['seed','order','sample','phase'])$(id).onchange=draw
draw()
