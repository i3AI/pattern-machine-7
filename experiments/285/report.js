const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=Object.keys(R[0].models),avg=f=>R.reduce((s,r)=>s+f(r),0)/R.length
options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6])
function draw(){
 let r=R[$('item').value],i=$('sample').value,b=[1,2,3].find(x=>x!==r.pair[0]),seq=[0,b,r.pair[0],r.pair[b]]
 $('demo').innerHTML='<svg viewBox="0 0 440 153" style="max-width:560px;width:100%" role="img" aria-label="A four move loop"><path d="M32 122V24H132V122Z" fill="#e0f3ec" stroke="#226061" stroke-width="3"/><circle cx="32" cy="122" r="6" fill="#bf493e"/><g font-size="14" fill="#142e39"><text x="6" y="74">↑ '+seq[0]+'</text><text x="70" y="17">'+seq[1]+' →</text><text x="140" y="74">↓ '+seq[2]+'</text><text x="64" y="142">← '+seq[3]+'</text><text x="185" y="52">Stack keeps '+seq.join(' ')+'</text><text x="185" y="86">Sum returns to (0, 0)</text></g></svg><p>Actual recent sequence · '+r.views[i].map((v,j)=>'view '+v+' → button '+r.actions[i][j]).join(' → ')+' → <b>view '+r.target[i]+'</b></p>'
 $('pairs').innerHTML=table(['Model','Memory address','Probability assigned to actual view'],K.map(k=>{const m=r.models[k];return [k,m.ids?m.ids[i]:'recent sequence',(m.pred[i]*100).toFixed(3)+'%']}))+'<p>Addresses are local to each model. Only equality within a model has meaning.</p>'
}
$('stats').innerHTML=table(['Method','Bits','Places represented','Precision','Recall','Rows'],K.map(k=>[k,avg(r=>r.models[k].loss).toFixed(4),...['states','precision','recall'].map(a=>k==='three'?'—':avg(r=>r.models[k][a]).toFixed(a==='states'?1:4)),avg(r=>r.models[k].rows).toFixed(1)]))
$('item').onchange=draw;$('sample').onchange=draw;draw()
