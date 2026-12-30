const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ordinary','flip','both'],D=['random','tile'],K=Object.keys(R[0].flip.random.models)
options('world',W);options('display',['Independent','Repeating']);options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6])
function draw(){
 const d=D[$('display').value],r=R[$('item').value][W[$('world').value]],M=r[d].models,i=$('sample').value,m=M.rewrite
 $('demo').innerHTML=table(['Original pair','Use instead','Physical check'],Object.entries(m.rules).map(([a,b])=>[a,b||'erase',a in m.bad?'Different endpoints':'Same endpoint']))
 $('trace').innerHTML=table(['Button','Cancel address','Rewrite address'],r.prefix.map((c,j)=>[c,M.cancel.examples[j]||'empty',m.examples[j]||'empty']))
 $('pairs').innerHTML='<p>Scored example · '+r.views[i].map((v,j)=>'color '+v+' → button '+r.actions[i][j]).join(' → ')+' → <b>color '+r.target[i]+'</b></p>'+table(['Method','Address ID','Probability assigned to actual color'],K.map(k=>[k,M[k].address?M[k].address[i]:'history',(100*M[k].pred[i]).toFixed(2)+'%']))+'<p>Address numbers are assigned separately within each model.</p>'
 $('stats').innerHTML=table(['World','Method','Loss','Precision','Recall','Mean addresses'],W.flatMap(w=>K.map(k=>[w,k,...['loss','precision','recall','states'].map(a=>a in M[k]?(R.reduce((s,t)=>s+t[w][d].models[k][a],0)/R.length).toFixed(a==='states'?1:4):'—')])))
}
for(const id of ['item','world','display','sample'])$(id).onchange=draw
draw()
