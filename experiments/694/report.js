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
const names=['Link','Even','Own','Scene','Rotated','Frozen','Direct','Membership','Type','Dense']
options('scene',['Connections','Forecasts']);options('sample',['Related','Unrelated','Largest Link error']);options('lag',Array.from({length:14},(_,i)=>'Channel '+i));options('region',['Related','Unrelated','All'].flatMap(t=>['Missing','Future','Regret','Type error'].map(h=>t+' · '+h)))
function draw(){
let k=n('seed'),d=R[k],a=d.data[n('sample')],i=n('region'),j=n('lag'),z=a.i,m=d.mate[z],t=Math.floor(a.t/14)
$('io').innerHTML=(!n('scene')?'<p>Measured connection strengths. Green endpoints actually share a context with their partners. Orange endpoints do not. Zero is the middle line.</p><svg role="img" aria-label="Connection strengths" viewBox="0 0 480 110" width="100%"><path stroke="gray" d="M0 50H480"/>'+d.W.map((v,l)=>'<rect x="'+l*30+'" y="'+(50-Math.max(0,v)*48)+'" width="25" height="'+(Math.abs(v)*48+.5)+'" fill="'+(d.ids[l]===d.ids[d.mate[l]]?'#008576':'#b85c33')+'"/><text fill="currentColor" x="'+l*30+'" y="108" font-size="11">'+l+'</text>').join('')+'</svg>':signals([['Actual readings',a.actual],['Link forecasts',a.p[0]],['Decision weights',a.goal]]))+'<p>Site '+z+' receives from '+m+' on tick '+a.t+'. The sender reported '+F(d.msg[t][m])+' on a scale from −1 to 1. The learned link was '+F(d.W[z])+'. Visible channels '+a.x.join(' and ')+', noisy readings '+V(a.y)+'. The correct map weight is '+a.use[8]+'.</p>'+table(['Method','Map weight','Now '+j,'Target','Next '+j,'Target','Choice','Regret'],names.map((name,l)=>[name,F(a.use[l]),F(a.p[l][j]),F(a.actual[j]),F(a.f[l][j]),F(a.next[j]),a.action[l],F(a.loss[l])]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
