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
const names=["Trace","Live","Broken","Error","One","Named","Local"],scenes=["A first","B first","C first","B return","A return","C return","Early returns","Late returns"]
options('scene',scenes);options('sample',['First menu','Largest Trace regret']);options('lag',Array.from({length:8},(_,i)=>i+1));options('region',scenes.flatMap(s=>[s+' · regret',s+' · squared error']))
function draw(){
let r=R[n('seed')],l=n('scene'),a=r.data[l][n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Menu '+a.t+'. Choices refer to the whole menu. Forecasts refer to action '+(j+1)+'.</p>'+signals([['Action settings',a.x[j]],['Goal weights',a.g]])+table(['Method','Predicted readings','Choice','Regret'],[...names.map((s,k)=>[s,V(a.p[k][j]),1+a.pick[k],F(a.loss[k])]),['True readings',V(a.y[j]),'–','–']])+table(['Action','True readings','Value'],a.y.map((z,t)=>[1+t,V(z),F(z.reduce((s,x,h)=>s+x*a.g[h],0))]))+table(['Router','Used before chunk','Trained after chunk'],["Trace","Live","Broken","Error","One"].map((s,k)=>[s,a.used[k]<0?'None':1+a.used[k],1+a.assigned[k]]))+'<h3>Memory choices across this world</h3><p>Each colored segment represents one chunk of eight batches. Orange, green and blue mean memories 1, 2 and 3. Hover for the batch number and true source.</p>'+["Trace","Live","Broken","Error","One"].map((s,k)=>'<p>'+s+'</p><svg viewBox="0 0 '+r.used.length+' 26" width="100%">'+r.assigned.map((v,t)=>t%8?'':'<rect x="'+t+'" width="8" height="26" fill="'+['#bd5a23','#00745f','#3a64bd'][v[k]]+'"><title>Batch '+t+' · '+['A','B','C','B','A','C'][r.visits[t]]+' · memory '+(1+v[k])+'</title></rect>').join('')+'</svg>').join('')
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
