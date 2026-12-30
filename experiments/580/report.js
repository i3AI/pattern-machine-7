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
options('visit',['Early','End of rotation','Last paired','B alone','A returns']);$('visit').value='3'
options('sample',['First decision','Largest Aligned error'])
options('metric',['Prediction error','Choice regret'])
const names=['Aligned','Raw','Anchor','Frozen','Known','Zero']
options('method',names.slice(0,5));options('reference',['Aligned','Raw','Anchor','Known'])
function show(){
let i=n('size'),r=DATA.rows[i*12+n('seed')],s=DATA.stats[i],z=n('visit'),p=10*n('task')+2*z+n('metric'),e=r.tasks[n('task')].samples[2*z+n('sample')],j=n('method'),v=r.view
$('signals').innerHTML='<p>Tick '+e.t+'. True effect for + is '+F(e.target)+'. Bars use independent scales.</p>'+signals([['Active input',e.input],[names[j]+' current values',e.current[j]],['Past trace',e.past[j]]])+table(['Method','Prediction','Sign','Regret'],names.map((name,k)=>[name,F(e.pred[k]),e.pred[k]>=0?'+':'−',F(Math.abs(e.target)-(e.pred[k]>=0?1:-1)*e.target)]))+'<details><summary>View translation at tick 3300</summary>'+signals([['Rotated B',v.B],['A predicted by current map',v.new],['A predicted by initial map',v.old],['Actual hidden A',v.A]])+'</details>'
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)+table(['Method','Initial overlap','Final overlap','Translation error'],names.slice(0,5).map((l,k)=>[l,...[r.overlap[0],r.overlap[r.overlap.length-1]].map(a=>k===4?'1':F(a[k])),F(r.translation[k])]))
}
for(let id of ['size','seed','task','visit','method','sample','metric','reference'])$(id).onchange=show
show()
