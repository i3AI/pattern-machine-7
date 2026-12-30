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

const names=['Select','Coin','Both','Direct','Relay','Parallel']
options('scene',['Path accuracy','Sensor values']);options('sample',['First','Worst Select decision']);options('lag',Array.from({length:8},(_,i)=>'Site '+i));options('region',['New images','Before reversal','After reversal'].flatMap(v=>['Regret','Effect error'].map(h=>v+' · '+h)))
function draw(){
let k=n('seed'),d=R[k].data,a=d.cases[n('sample')],i=n('region'),j=n('lag')
let plot='<svg role="img" aria-label="Fraction choosing expected paths" viewBox="0 0 460 130" width="100%"><path d="M197 0V120M389 0V120" stroke="#778899"/>'+[0,1].map(l=>'<polyline fill="none" stroke="'+['#008576','#b85c33'][l]+'" stroke-width="2" points="'+d.matches.map((v,b)=>(5+b)+','+(120-110*v[l])).join(' ')+'"/>').join('')+'</svg>'
$('io').innerHTML=(n('scene')?signals([['Current sensors',a.x[j]],['Next site',a.x[(j+1)%8]]]):plot+'<p>Measured fraction matching prompt (green) and delayed (orange) paths from zero to one. Vertical lines mark reversal and test.</p>')+'<p>Block '+a.t+', tick '+a.j+', goal '+a.g+'. Reader '+j+' gets numbers from sites '+j+' and '+((j+1)%8)+'. Columns show direct messages then second messages where available. For Select and Coin only the two retained values appear.</p>'+signals([['True effects at 2 and 8 ticks',a.truth[j]],['Noisy observations after applying command sign',a.target[j]]])+table(['Model','Inputs to reader','Forecast','Choice','Regret'],names.map((v,l)=>{let m=a.msg[Math.max(0,l-2)][j];return [v,V(l<2?(l?a.coin:a.direct)[j].map((b,h)=>m[h+(b?0:2)]):m.slice(0,l===3||l===4?2:4)),V(a.p[l][j]),a.act[l],F(a.loss[l])]}))+'<details><summary>Global decision inputs</summary>'+table(['Site','Goal weights','Actual',...names],a.goal.map((g,l)=>[l,V(g),V(a.truth[l]),...a.p.map(z=>V(z[l]))]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
