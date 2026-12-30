const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Value','Margin','Random','Compact','Eight','Joint8','Late','Full'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('period',['Before change','After change']);options('sample',['First','Highest Value loss','Largest gain over Compact']);options('query',[1,2,3,4]);options('field',['Both','Motion','String'])
function draw(){
 const v=+$('period').value,j=+$('field').value,h=+$('query').value,e=R[+$('item').value].examples[3*v+(+$('sample').value)],q=e.q[h]
 $('demo').textContent='Tick '+(e.t+1)+' · '+['Motion','String'][(q>>4)%2]+' · '+[1,4,8,16][q>>5]+' ticks ahead at '+22.5*(q%16)+'°. Actual movement '+F(e.truth[h])+'. Estimated gain '+F(e.gain[h])+'.'
 $('pairs').innerHTML=table(['Method','Asked about','Prediction','Actual','Loss'],K.map((k,i)=>[k,i<3?e.ask[i]+1:i===6?e.late.map(x=>x+1).join(', '):i===7?'All':'None',F(e.pred[i][h]),F(e.truth[h]),F(e.loss[i][h])]))
 $('inputs').innerHTML=table(['Centered samples or message','Values'],[['Shared',vec(e.input[0].slice(0,4))],...e.input.map((a,i)=>['Private '+(i+1),vec(a.slice(4))]),['Compact',vec(e.message)],['Full contributions',vec(e.parts[h])],['Offset',F(e.intercept[h])]])
 const avg=(i,m)=>R.reduce((s,r)=>{const p=r.periods[v];return s+(j?p.fields[j-1]:p.total)[i][m]},0)/R.length
 $('stats').innerHTML=table(['Method','Words','Loss','Squared error'],K.map((k,i)=>[k,[8,8,8,4,8,8,8,16][i],F(avg(i,0))+'<div style="height:8px;background:#11867e;width:'+200*avg(i,0)+'px"></div>',F(avg(i,1))]))
}
for(const id of ['item','sample','period','field','query'])$(id).onchange=draw
draw()
