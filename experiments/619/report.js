const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}


const R=DATA.rows,regions=['Changing groups · recovery','Original groups · return','Digit patches','Waves','Other vectors']
const avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
const lives=Array.from({length:12},(_,i)=>'Life '+i)
options('life',lives)
options('sample',['First step · largest harm among hidden sites','Worst step versus Prior · largest harm among hidden sites'])
function inputs(a,p,names,codes){
return '<p>Step '+a.t+', hidden site '+a.j+'. Sensors use eight local coordinates. The answers are shown after the predictions were made.</p>'+table(['Visible sender','Previous input','New input','Message'],a.v.map((i,k)=>[i,V(a.prev[i]),V(a.seen[k]),V(codes[k])]))+'<p>Previous input at hidden site '+V(a.prev[a.j])+'</p>'+table(['Prediction','Eight numbers','Squared error'],names.map((x,i)=>[x,V(p[i]),F(p[i].reduce((s,v,j)=>s+(v-a.target[j])**2,0)/8)]))+signals([['Correct answer',a.target],[names[0],p[0]]])+'<p>Green bars show positive values and orange bars show negative ones. Each row scales independently.</p>'}

options('region',[...regions,'Prose','Code'])
options('side',['Other four','Training three'])
const names=['Learned','Variance','Random','Full','Prior']
function draw(){
let i=n('region'),s=1-n('side'),d=i>4,k=d?12:n('life'),j=d?i-5:i,a=R[k].samples[2*j+n('sample')]
$('life').disabled=d
$('io').innerHTML='<p>Messages shown are from Learned. Recipients eligible for this target receive messages from sites '+a.v.filter(v=>((a.j-v+8)%8>=4)==s).join(', ')+' (blank means no message).</p>'+inputs(a,a.pred[s],names,a.codes.map(x=>x[0]))+table(['Sender','Variance','Random','Full'],a.v.map((v,l)=>[v,V(a.codes[l][1]),V(a.codes[l][2]),V(a.seen[l].map((x,m)=>x-a.base[v][m]))]))
let b=d?R[12].windows[j].map(x=>x[s]):R.slice(0,12).map(x=>x.cost[j][s])
$('scores').innerHTML=table(['Method','Mean','Learned wins / 12'],avg(b).map((v,h)=>[names[h],F(v),h?b.filter(x=>x[0]<x[h]).length:'—']))+table([d?'Window':'Life',...names],b.map((x,l)=>[l,...x.map(F)]))
}
for(let id of ['region','side','life','sample'])$(id).onchange=draw
draw()
