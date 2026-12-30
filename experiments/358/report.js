const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Value','Accurate','Diverse','Equal','Random','Subspace','Full'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('family',['Shared','Private']);options('split',['Ordinary','Changed']);options('sample',['First','Worst Value error','Largest gain over Random'])
function draw(){
 const j=+$('family').value,h=+$('split').value,r=R[+$('item').value],e=r.examples[6*j+3*h+(+$('sample').value)]
 $('demo').textContent='New control '+(e.control+1)+', setting '+e.action+'. Readings ['+vec(e.x)+']. Correct meter '+F(e.truth)+'.'
 $('pairs').innerHTML=table(['Model','Original controls chosen','Message','Forecast','Squared error'],K.map((k,i)=>[k,i<5?r.picks[i].map(t=>(t+1)+(r.private[t]?' private':' shared')).join(', '):'All combined',vec(e.codes[i]),F(e.pred[i]),F(e.loss[i])]))
 $('inputs').innerHTML=table(['Control','Sensors','Sign','Initial forecast','Actual','Readers in table order'],r.familiar.map(e=>[e.control+1,vec(e.x),e.action,F(e.candidate),F(e.truth),vec(e.pred)]))
 $('stats').innerHTML=table(['Method','Shared','Private'],K.map((k,i)=>[k,...[0,1].map(t=>{const a=R.reduce((s,r)=>s+r.score[h][t][i],0)/R.length;return F(a)+'<div style="height:7px;background:#11867e;width:'+a*75+'px"></div>'})]))
}
for(const id of ['item','sample','split','family'])$(id).onchange=draw
draw()
