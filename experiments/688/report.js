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

const names=['Adaptive','Fixed','Shift','Clock','Marked','Rate','No memory','Local','Half','Last']
options('scene',['Period 1','Period 2','Period 3','Period 4']);options('sample',['First','Worst Adaptive']);options('lag',['Unseen','Withdrawn later or already withdrawn']);options('region',['Slow late','Slow unseen','Slow withdrawn final','Slow withdrawn first','Rapid late','Rapid unseen','Rapid withdrawn final','Rapid withdrawn first','Combined unseen','Early after switches','Sign changed','Sign stable'])
function draw(){
let k=n('seed'),s=n('scene'),d=R[k],a=d.data[s][n('lag')][n('sample')],i=n('region'),[u,A,B,h,pr,q,o,v]=a.features,[c,b,l,r,y,reset,rate,flip]=a.input
let plot='<svg viewBox="0 0 800 150" width="100%" role="img" aria-label="Estimated and actual renewal rates">'+d.rates.map((row,t)=>'<path d="M'+(10+192*t)+' '+(135-200*((k+t)%2?.55:.04))+'h192" stroke="#b85c33" stroke-width="3"/><polyline fill="none" stroke="#008576" stroke-width="2" points="'+row.slice(0,192).map((z,j)=>(10+192*t+j)+','+(135-200*z)).join(' ')+'"/>').join('')+'</svg>'
$('io').innerHTML=plot+'<p>Estimated renewal rate (green) and actual rate (orange) across four periods. World '+k+' starts '+(k%2?'rapid':'slow')+'. Selected test block '+a.t+', tick '+a.i+', stream '+a.j+'. Setting '+c+', button '+b+', light '+l+', condition '+r+'. Answer '+y+'.</p><p>Hidden from Adaptive during prediction. Rate '+rate+', renewal '+reset+', sign change '+flip+'. Light alone gives '+F(a.pred[7])+'.</p>'+table(['Method','Earlier +','Cue +','Renewal','Rule +','If +','If −','Before light','Forecast +','Target'],names.map((name,t)=>{let z=t<6?t:0,off=[7,9].includes(t);return [name,...(off?Array(6).fill('–'):[F(pr[z]),F(u[z]),F(t===6?1:h[z]),F(t===6?u[z]:q[z]),F(A[z]),F(B[z])]),t===7?'–':F(t===9?a.last:t===6?u[z]*A[z]+(1-u[z])*B[z]:v[z]),F(a.pred[t]),+(y>0)]}))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
