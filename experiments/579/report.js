const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}
options('size',['16 inputs','64 inputs']);options('seed',Array.from({length:12},(_,i)=>'World '+i))

options('task',['First question','Second question'])
options('visit',['A','B alone','A returns']);$('visit').value='1'
options('sample',['First decision','Largest Cross error'])
options('metric',['Prediction error','Choice regret'])
const names=['Cross','Self','Random','Displaced','Full','Known','Zero']
options('method',names.slice(0,6));options('reference',['Cross','Self','Full','Known'])
function show(){
let i=n('size'),r=DATA.rows[i*12+n('seed')],s=DATA.stats[i],z=n('visit'),p=6*n('task')+2*z+n('metric'),e=r.tasks[n('task')].samples[2*z+n('sample')],j=n('method'),v=r.view
$('signals').innerHTML='<p>Tick '+e.t+'. Actual effect for + is '+F(e.target)+'. Bars use independent scales.</p>'+signals([['Only visible view',e.input],[names[j]+' current input',e.current[j]],['Previous trace',e.past[j]]])+table(['Method','Predicted effect','Sign','Regret'],names.map((name,k)=>[name,F(e.pred[k]),e.pred[k]>=0?'+':'−',F(Math.abs(e.target)-(e.pred[k]>=0?1:-1)*e.target)]))+'<details><summary>View predictions on reserved tick 2112</summary>'+signals([['A',v.A],['B held by evaluator',v.B],['B predicted from A',v.ab],['A predicted from B',v.ba],['Displaced prediction of A',v.off],['Next A predicted from A',v.selfmap],['Actual next A',v.nextA]])+'</details>'
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)+table(['Method','Shared directions retained in selected world'],names.slice(0,5).map((l,k)=>[l,(100*r.overlap[k]).toFixed(1)+'%']))+table(['Additional prediction in selected world','Error'],['A to B','B to A','Displaced B to A'].map((l,k)=>[l,F(r.viewscores[k])]))
}
for(let id of ['size','seed','task','visit','method','sample','metric','reference'])$(id).onchange=show
show()
