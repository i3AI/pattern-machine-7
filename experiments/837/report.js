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
const names=["Proposal","Fast","Delayed","Repeat","Flat"],phases=["Final ink visit · missing readings","Final ink visit · clean forecast","Final ink visit · rule change error","Final code visit · missing readings","Final code visit · clean forecast","Final code visit · rule change error","Previous ink visit · missing readings","Previous ink visit · clean forecast","Previous ink visit · rule change error","Previous code visit · missing readings","Previous code visit · clean forecast","Previous code visit · rule change error","Ink return · first 128 · missing readings","Ink return · first 128 · clean forecast","Ink return · first 128 · rule change error","Code return · first 128 · missing readings","Code return · first 128 · clean forecast","Code return · first 128 · rule change error"]
options('scene',phases);options('sample',['First','Worst for Feedback']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.block?a.pred[j][0]:a.pred[j],target=a.block?a.truth[0]:a.truth,clean=a.mask.every(Boolean),map=[0,0,1,2,0],raw=R[n('seed')].failed_example,fmt=x=>x<0?'–':F(x)
$('io').innerHTML='<p>Frame '+a.i+' · '+names[j]+' · '+(a.block?'first position’s 25 changes':clean?'before any readings arrived':'only hidden rows count toward the score')+'. Bars scale separately.</p>'+signals([['Prediction',p],['Actual',target]])+table(['Position','Input now','Forecast','Target','Scored'],p.map((x,h)=>[h+1,clean||a.block?'Pending':fmt(a.x[11][h]),F(x),F(target[h]),a.block||clean||!a.mask[h]?'Yes':'No']))+'<details><summary>Earlier evidence and internal forecasts</summary>'+table(['Frame','Readings · dash means missing'],a.x.slice(0,11).map((z,h)=>[a.i-11+h,z.map(b=>b<0?'–':b.toFixed(2)).join(' ')]))+table(['Earlier block','Mean errors'],a.history.map((z,h)=>[h+1,V(z)]))+(!a.block&&j!=1&&j!=4?signals([['Fast prior',a.fast],['Proposed change',a.proposal[map[j]]],['Weight',a.gain[map[j]]]]):'')+'</details><details><summary>Change inputs and early Raw example · block 3</summary>'+table(['Previous change at position one','Raw input mean'],a.top.map((z,h)=>[V(z[0]),V(a.raw[h])]))+table(['Raw inputs for failed control'],raw.x.map(z=>[V(z)]))+signals([['Early Raw forecast',raw.forecast],['Actual change',raw.target]])+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
