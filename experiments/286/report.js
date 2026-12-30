const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ordinary','flip','both'],K=Object.keys(R[0].flip.models),labels=['neither','first','second','both'],avg=f=>R.reduce((s,r)=>s+f(r),0)/R.length
options('world',W);options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6]);$('world').value='1'
function draw(){
 const r=R[$('item').value][W[$('world').value]],i=$('sample').value
 $('demo').innerHTML=table(['Pair reversing','Predicted loops','Mismatches','Global contradictions'],labels.map((v,j)=>[v,r.tests[j],Math.round(r.tests[j]*r.local[j]),r.glob[j]]))+'<p>Actual · '+labels[r.actual]+' &nbsp; Local · '+labels[r.rules.local]+' &nbsp; Global · '+labels[r.rules.globalFit]+'</p>'
 const dot=v=>'<span style="display:inline-block;width:24px;height:24px;border:2px solid #245168;border-radius:50%;background:'+(v?'#245168':'white')+'" title="Color '+v+'"></span>'
 $('pairs').innerHTML='<p>Transfer history and actual outcome · '+r.views[i].map((v,j)=>dot(v)+' button '+r.actions[i][j]+' → ').join('')+dot(r.target[i])+'</p>'+table(['Method','Address','Probability of actual color'],K.map(k=>{const m=r.models[k];return [k==='globalFit'?'global':k,m.address?m.address[i]:'history',(100*m.pred[i]).toFixed(2)+'%']}))
}
$('stats').innerHTML=table(['Method','Ordinary bits','Flip bits','Both bits','Both precision','Both recall'],K.map(k=>[k==='globalFit'?'global':k,...W.map(w=>avg(r=>r[w].models[k].loss).toFixed(4)),...['precision','recall'].map(a=>k==='recent'?'—':avg(r=>r.both.models[k][a]).toFixed(4))]))
for(const id of ['item','world','sample'])$(id).onchange=draw
draw()
