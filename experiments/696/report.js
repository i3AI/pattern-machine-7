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
const names=['Local','One','Clock','Joint','Shift','Identity','Adapt']
options('scene',['Retrieval history','Local coordinates']);options('sample',['Return onset','Return +32','New onset','New +32','Largest Local regret']);options('lag',['Site 0','Site 1','Site 2','Site 3']);options('region',['Return','New combinations'].flatMap(v=>['first two','2–15','16 onward'].flatMap(h=>['Brier','Regret'].map(t=>v+' · '+h+' · '+t))))
function draw(){
let k=n('seed'),d=R[k],a=d.data[n('sample')],j=n('lag'),i=n('region')
let plot='<svg role="img" aria-label="Local and whole network retrieval" viewBox="0 0 620 150" width="100%">'+[0,2].map((l,h)=>'<polyline fill="none" stroke="'+['#008576','#b85c33'][h]+'" stroke-width="2" points="'+d.choices.map((r,t)=>(8+600*t/d.choices.length)+','+(55+h*74-21*r[l][j])).join(' ')+'"/>').join('')+'</svg>'
$('io').innerHTML=(n('scene')?signals([['Local coordinates',a.V[0][j]]]):plot+'<p>Actual memory choices from the first return through all new combinations. Green shows Local and orange Joint. Within each trace, the three heights from bottom to top denote saved copies 0 and 1 and the working copy.</p>')+'<p>Tick '+a.t+', site '+j+'. Sensor '+a.i[j]+' reads '+a.x[j]+'. Predict sensor '+a.j[j]+' whose answer was '+a.y[j]+'. Forecasts give probability of +1.</p>'+table(['Model','First coordinate','Second coordinate','Forecast','Target','Choice','Regret'],names.map((v,l)=>[v,F(a.V[l][j][a.i[j]]),F(a.V[l][j][a.j[j]]),F(a.p[l][j]),+(a.y[j]>0),a.act[l],F(a.loss[l])]))+table(['Site','Observed','True output','Goal weight',...names],a.x.map((v,b)=>[b,v,a.y[b],F(a.goal[b]),...a.p.map(p=>F(p[b]))]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
