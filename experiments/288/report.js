const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ordinary','flip','both'],K=Object.keys(R[0].flip.models)
options('world',W);options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6,7,8]);$('world').value='2';$('item').value='6';$('sample').value='4'
function draw(){
 const w=W[$('world').value],r=R[$('item').value][w],M=r.models,i=$('sample').value,s=r.obs[i],bit=n=>'<span style="display:inline-block;padding:4px 10px;border-radius:6px;background:'+(n%2?'#b8ebc7':'#e0e9f0')+';color:#142e39">'+(n>>1)+' '+(n%2)+'</span>'
 $('demo').innerHTML='<p>Start '+bit(s[0])+' · Actual light after five presses of 0 · '+r.target[i]+'</p>'+table(['First','Stop','Then 0','Then 1','Then 2','Then 3'],[0,1,2,3].map(j=>[j,...s.slice(1+j*5,6+j*5).map(bit)]))
 $('pairs').innerHTML=table(['Method','Moves','Off / on examples','Predicted on'],K.map(k=>[k,[0,8,40][M[k].depth[i]],M[k].counts[i].join(' / '),M[k].pred[i].toFixed(3)]))
 $('stats').innerHTML=table(['Method','Error','Ideal error','Test moves per visit','Training moves','Groups','Stored keys'],K.map(k=>[k,...['loss','risk','probes','trainCost','groups','stored'].map(a=>(R.reduce((s,t)=>s+t[w].models[k][a],0)/20).toFixed(['loss','risk'].includes(a)?4:2))]))
}
for(const id of ['item','world','sample'])$(id).onchange=draw
draw()
