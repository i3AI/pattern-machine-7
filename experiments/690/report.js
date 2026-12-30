const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

const R=DATA.rows,avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)

const names=['Two','One','Displaced','Frozen','Table','True'],phases=['Before','Immediate','After learning']
options('scene',['24 sensors','192 sensors']);options('sample',phases);options('region',[24,192].flatMap(z=>phases.flatMap(p=>['All','Affected','Unaffected','Expected'].map(h=>z+' · '+p+' · '+h))))
function sensors(){options('lag',Array.from({length:n('scene')?192:24},(_,i)=>'Sensor '+i));draw()}
function draw(){
let k=n('seed'),s=n('scene'),d=R[k].data[s],a=d.records[n('sample')],i=n('region'),j=n('lag'),m=d.mate[j],v=a.v[0]
let plot='<svg role="img" aria-label="Learned coordinates of each sensor" viewBox="0 0 300 260" width="100%"><path d="M25 130H275M150 5V255" stroke="gray"/>'+v.map(([x,y],t)=>'<circle cx="'+(150+120*x)+'" cy="'+(130-120*y)+'" r="'+([m,j].includes(t)?6:3)+'" stroke="'+([m,j].includes(t)?'#333':'none')+'" fill="'+(d.flip[t]?'#b85c33':'#008576')+'"><title>Sensor '+t+'</title></circle>').join('')+'</svg>'
$('io').innerHTML=plot+'<p>Measured sensor coordinates. Orange sensors change source halfway through training. Outlines identify the selected pair. The axes have no assigned meaning.</p><p>First test draw. Sensor '+j+' reported '+a.x[j]+'. Sensor '+m+' actually reported '+a.y[j]+'. Table has no observations for this pair. True gets the actual relationship.</p>'+table(['Method','Observed vector','Partner vector','Relationship','Forecast +','Target'],names.map((v,l)=>[v,...[j,m].map(h=>l<4?V(a.v[l][h].slice(0,l===1?1:2)):'–'),F(a.w[l][j]),F(a.p[l][j]),+(a.y[j]>0)]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','sample','lag','region'])$(id).onchange=draw
$('scene').onchange=sensors;sensors()
