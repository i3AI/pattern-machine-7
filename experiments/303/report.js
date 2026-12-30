const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['dense+','dense-','sparse+','sparse-'],L=['Dense right','Dense left','Sparse right','Sparse left'],K=['Switch','Single','Random','Identity'],F=x=>x.toFixed(4)
options('world',L);options('item',R.map(r=>r.seed));options('tick',[2,5,11]);options('window',['Tick 5 onward','First four ticks'])
function draw(){
 const r=R[+$('item').value],z=r[W[+$('world').value]],e=z.examples[+$('tick').value]
 $('demo').textContent='Predictor 1 probability '+(100*e.prob[0]).toFixed(1)+'%. Its training direction label is '+(r.flip?'left':'right')+'. Late direction accuracy here is '+(100*z.agreement).toFixed(1)+'%.'
 const rows=[...e.input,...e.parts,...e.pred,e.target]
 $('pairs').innerHTML=table(['Site',1,2,3,4,5,6,7,8],['Two ticks ago','Previous','Predictor 1','Predictor 2',...K,'Actual'].map((k,i)=>[k,...rows[i].map(x=>'<span style="padding:3px;background:rgba('+(x<0?'223,134,55':'54,165,157')+','+Math.abs(x)*.65+')">'+x.toFixed(2)+'</span>')]))
 const key=+$('window').value?'early':'late'
 const mean=fn=>R.reduce((s,a)=>s+fn(a),0)/R.length
 $('stats').innerHTML=table(['Pattern',...K,'Late direction'],W.map((w,i)=>[L[i],...K.map((_,j)=>F(mean(a=>a[w][key][j]))),(100*mean(a=>a[w].agreement)).toFixed(1)+'%']))
}
for(const id of ['world','item','tick','window'])$(id).onchange=draw
draw()
