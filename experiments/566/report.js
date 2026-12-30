const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}
options('family',['Diffusion','Rotation']);options('size',['48 familiar','192 familiar']);options('seed',Array.from({length:12},(_,i)=>'World '+i))
const l=['Predictive','Variance','Fixed','Full','Direct','Broken','Ideal']
options('sample',['First new request','Worst new request for Predictive','First returning request','Worst returning request for Predictive'])
options('visit',['Familiar 12','Familiar 20','Familiar 24','New 13','New 16','New 20']);$('visit').value='5'
options('metric',['Regret','Mean squared error']);options('reference',['Predictive','Variance','Full','Ideal'])
function show(){
let i=n('family')*2+n('size'),r=DATA.rows[i*12+n('seed')],e=r.examples[n('sample')],s=DATA.stats[i],z=n('visit'),b=n('metric')
$('signals').innerHTML='<p>At sweep '+e.step+' the positive button '+e.button+' gives the following measurements. Bars use separate scales. Hover for values.</p>'+signals([['Most recent early reading, sign corrected',e.observed],['Predicted early input',e.fast],['Predictive coordinates',e.code],['Broken input',e.broken],['Ideal input',e.early],['Correct late response',e.target]])+table(['Model','Predicted late response to this same positive button'],l.map((name,j)=>[name,V(e.out[j])]))+signals([['Goal direction',e.q]])+'<p>Best possible score '+F(e.best)+'. Signed choices count from one within each bank.</p>'+table(['Method','Choice','Predicted response','Correct response','Regret'],l.map((name,j)=>[name,e.choices[j],V(e.pred[j]),V(e.truth[j]),F(e.best-e.q.reduce((a,v,k)=>a+v*e.truth[j][k],0))]))
$('summary').innerHTML=compare(s.cost[[11,19,23,12,15,19][z]][+(z>2)][b],s.effects[z][n('reference')][b],l)
}
for(let id of ['family','size','seed','sample','visit','metric','reference'])$(id).onchange=show
show()
