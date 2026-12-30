const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=Object.keys(R[0][2].loss),f=x=>x.toFixed(4),avg=a=>a.reduce((s,x)=>s+x,0)/a.length
options('world',[2,3,4]);options('item',R.map(r=>r.seed));options('path',[1,2,3,4,5,6]);$('item').value='4'
function draw(){
 const n=2+Number($('world').value),d=R[$('item').value][n],g=d.goals[$('goal').value],i=$('path').value
 $('demo').innerHTML='<p>Tiles <code>'+d.test[i].join('')+'</code> · Actual lamp '+g.target[i]+'</p>'+table(['Method','Probability on','Old groups or configurations'],K.map(k=>[k,f(g.models[k].pred[i]),g.models[k].states||'—']))+'<p>'+(g.ideal?'Indistinguishable to the first lamp forever under matched tests · '+g.ideal.map(([y,s])=>(s||'empty')+' gives '+y).join(' and '):'The complete first-lamp state can distinguish all answers for this lamp.')+'</p>'
 $('train').innerHTML=table(['Path','Answer'],d.train.map((s,j)=>[s.join('')||'empty',g.labels[j]]))
 $('stats').innerHTML=table(['Method','2 lanes','3 lanes','4 lanes','Old tests · '+n+' lanes'],K.map(k=>[k,...[2,3,4].map(j=>f(avg(R.map(r=>r[j].loss[k])))),avg(R.map(r=>r[n].goals[0].models[k].queries||0)).toFixed(1)]))
}
function reset(){options('goal',Array.from({length:1+Number($('world').value)},(_,i)=>i+1));draw()}
$('world').onchange=reset;for(const id of ['item','goal','path'])$(id).onchange=draw
reset()
