const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Loop','Cut','Stay','Marked'],F=x=>x.toFixed(4),pct=x=>(100*x).toFixed(2)+'%',L='ABCD'
options('stream',['Structured','Independent']);options('item',R.map(r=>r.seed));options('visit',[401,402,501])
function draw(){
 const A=R.map(r=>r[+$('stream').value?'independent':'structured']),a=A[+$('item').value],e=a.examples[+$('visit').value]
 $('demo').textContent='Previous winner '+L[a.names[e.previous]]+'. Actual new machine '+L[e.rule]+'. Estimated chance of a switch on this tick '+pct(e.hazard)+'. The bars show what the learner expects if a switch occurs.'
 const bar=x=>pct(x)+'<div style="background:#20786d;height:7px;width:'+100*x+'%"></div>'
 $('bars').innerHTML=table(['Machine','Loop','Marked'],[0,1,2,3].map(i=>[L[i],bar(e.prob[a.names.indexOf(i)]),bar(e.marked[i])]))
 $('pairs').innerHTML=table(['Channel',1,2,3,4,5,6],[['Input',...e.x.map(F)],...K.map((k,i)=>[k,...e.pred[i].map(F)]),['Actual',...e.y.map(F)]])
 const avg=fn=>A.reduce((s,r)=>s+fn(r),0)/A.length
 $('stats').innerHTML='<p>Recognition '+pct(avg(r=>r.accuracy))+'. Next machine correct for Loop '+pct(avg(r=>r.next))+' and Marked '+pct(avg(r=>r.marked))+'.</p>'+table(['Method','First tick','All ticks'],K.map((k,i)=>[k,...['first','all'].map(b=>avg(r=>r[b][i]).toFixed(5))]))
}
for(const id of ['item','visit','stream'])$(id).onchange=draw
draw()
