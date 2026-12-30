const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Joint','Frozen','Recent','Marginal','Full','Known'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('split',['Ordinary','Shifted']);options('sample',['First','Largest final A error for Joint','Largest final B error for Joint'])
function draw(){
 const j=+$('split').value,r=R[+$('item').value],e=r.examples[3*j+(+$('sample').value)]
 $('demo').textContent='Panel '+(e.t+1)+'. Readings ['+vec(e.x)+']. Forces ['+vec(e.force)+']. Initial Joint message ['+vec(e.first)+']. Code change '+F(r.change)+'.'
 $('pairs').innerHTML=table(['Model','A before','A after','A target','B after','B target'],K.map((k,i)=>[k,F(e.pred[i][0]),F(e.pred[i][1]),F(e.truth[1]),F(e.pred[i][2]),F(e.truth[2])]))
 $('inputs').innerHTML=table(['Method','Final message'],K.map((k,i)=>[k,vec(e.codes[i])]))
 $('stats').innerHTML=table(['Method','A before','A after','B after'],K.map((k,i)=>[k,...[0,1,2].map(t=>{const a=R.reduce((s,u)=>s+u.score[j][i][t],0)/R.length;return F(a)+(t?'<div style="height:7px;background:#11867e;width:'+a*850+'px"></div>':'')})]))
}
for(const id of ['item','sample','split'])$(id).onchange=draw
draw()
