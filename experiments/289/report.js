const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ordinary','flip','both'],T=['single','four'],K=Object.keys(R[0].flip.single.models)
options('world',W);options('task',T);options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6])
function draw(){
 const w=W[$('world').value],t=T[$('task').value],r=R[$('item').value][w],M=r[t].models,i=$('sample').value,y=r.target[i].slice(0,t==='single'?1:4),read=j=>r.obs[i][j].toString(2).padStart(2,'0')
 const path=j=>String(Math.floor((j-1)/5))+((j-1)%5?String((j-1)%5-1):'')+' → '+read(j)
 $('demo').innerHTML='<p>Origin '+read(0)+' · Actual lights '+y.join(' ')+'</p>'+table(['Method','Local checks','Answers','Moves','Errors'],K.map(k=>{let e=M[k].examples[i];return [k,e.path.map(path).join(' · ')||'none',e.pred.map((x,j)=>x+(e.decision[j]<0?'✓':'')).join(' '),e.moves,e.pred.filter((x,j)=>x!==y[j]).length]}))
 $('stats').innerHTML=table(['Method','Training moves','Test travel','Wrong bits','Cost at 2,048','Cost at 100,000'],K.map(k=>[k,...['training','travel','errors','short','long'].map(a=>(R.reduce((s,r)=>s+r[w][t].models[k][a],0)/R.length).toFixed(a==='errors'?4:2))]))
}
for(const id of ['item','world','task','sample'])$(id).onchange=draw
draw()
