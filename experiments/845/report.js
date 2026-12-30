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
const names=["Compete","Sensory","Blind","Live","Half","True"],phases=["Ink · regret","Ink · orientation errors","Ink · current skill","Ink · other skill","Prose · regret","Prose · orientation errors","Prose · current skill","Prose · other skill"]
options('scene',phases);options('sample',['First','Worst live example']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.P[j]
let bar=x=>'<span style="display:inline-block;background:#16827b;height:9px;width:'+Math.round(90*x)+'px"></span> '+F(x)
$('io').innerHTML='<p>Block '+(a.i+1)+' · '+names[j]+' · '+(a.sign>0?'maximize':'minimize')+' sensor '+(a.pos+1)+'. Bars show measured predictions and outcomes.</p>'+table(['Plan','Prediction','Actual','Chosen'],a.P[j].map((_,h)=>[h+1,bar(p[h]),bar(a.truth[j][h]),a.choice[j]==h?'✓':'']))+'<p>Copy used '+(1+a.sel[j])+' · copy trained '+(1+a.nxt[j])+'.</p>'+table(['Source','Share of updates to copy 2'],R[n('seed')].routing.map((z,h)=>[h?'Prose':'Ink',F(z[j])]))+'<details><summary>Visible history and learned inputs</summary>'+signals([['Fast',a.F[j]],['Slow',a.S[j]],['Last centered mean',a.last[j]],['Camera order before reversal (zero based)',a.pose[j]]])+table(['Frame','Visible camera readings after movement'],a.view[j].map((z,h)=>[h+1,z.map(b=>b<0?'–':b.toFixed(2)).join(' ')]))+'<p>Reversal estimate '+Number(a.flip[j])+' · actual '+a.rev+' (1 means reversed).</p></details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
