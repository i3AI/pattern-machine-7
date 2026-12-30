const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['structured','independent'],K=['Loop','Neutral','Persist','History','Label']
options('world',['Repeating','Random']);options('item',R.map(r=>r.seed));options('visit',[400,401,402,501]);options('method',K)
function draw(){
 const A=R.map(r=>r[W[+$('world').value]]),e=A[+$('item').value].examples[+$('visit').value],i=+$('method').value
 $('demo').textContent='Actual direction was '+(e.direction?'left':'right')+'. '+K[i]+' gave the two forecasts '+e.prior[i].map(x=>(100*x).toFixed(1)+'%').join(' and ')+'. Orange means negative, green positive. Stronger colors show larger magnitudes.'
 const rows=[e.input,...e.parts[i],...e.pred,e.target]
 $('pairs').innerHTML=table(['Site',1,2,3,4,5,6,7,8],['First frame',K[i]+' predictor 1',K[i]+' predictor 2',...K,'Actual'].map((k,t)=>[k,...rows[t].map(x=>'<span style="padding:3px;background:rgba('+(x<0?'223,134,55':'54,165,157')+','+Math.abs(x)*.65+')">'+x.toFixed(2)+'</span>')]))
 $('stats').innerHTML=table(['Method','Last 100 dense','First 20 two-mark','All 200 two-mark','Later moves'],K.map((k,i)=>[k,...['dense','early','first','later'].map(key=>(A.reduce((s,a)=>s+a[key][i],0)/A.length).toFixed(5))]))
}
for(const id of ['world','item','visit','method'])$(id).onchange=draw
draw()
