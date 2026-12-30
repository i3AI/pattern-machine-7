const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Cooperate','Independent','Shuffle','Local','Global','Full'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('period',['Before change','After change']);options('sample',['First','Largest Cooperate error','Largest gain over Independent']);options('field',['Motion','String']);options('lag',[1,4,8,16]);$('lag').value='3';$('field').value='1'
function draw(){
 const v=+$('period').value,j=+$('field').value,h=+$('lag').value,e=R[+$('item').value].examples[3*v+(+$('sample').value)]
 $('demo').textContent='Tick '+(e.t+1)+'. Actual movement ['+vec(e.actual[h][j])+']. Each prediction gives horizontal and vertical movement. The example ranking averages both processes and all four delays.'
 $('pairs').innerHTML=table(['Method','Forecast','Squared distance'],K.map((k,i)=>[k,vec(e.forecast[i][h][j]),F(e.loss[i][h][j])]))
 $('inputs').innerHTML=table(['Input or message','Numbers'],[['Shared',vec(e.input[0].slice(0,4))],...e.input.map((a,i)=>['Private '+(i+1),vec(a.slice(4))]),...K.map((k,i)=>[k,vec(e.code[i])])])
 const avg=f=>R.reduce((s,r)=>s+f(r.periods[v]),0)/R.length
 $('stats').innerHTML=table(['Method','Selected delay','All four delays','Message overlap'],K.map((k,i)=>{const a=i<4?avg(p=>p.overlap[i]):0;return [k,F(avg(p=>p.error[i][h][j])),F(avg(p=>p.error[i].reduce((s,b)=>s+b[j]/4,0))),i<4?F(a)+'<div style="height:8px;background:#11867e;width:'+100*a+'px"></div>':'One reader input']}))
}
for(const id of ['item','sample','period','field','lag'])$(id).onchange=draw
draw()
