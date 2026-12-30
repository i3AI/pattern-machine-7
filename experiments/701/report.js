const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','Slice'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'Slice '+i))

const R=DATA.rows,avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
const names=['Learned','Local','Equal','Count','Longest','Marginal','Separate','Fresh'],src=['Prose','Code','Pixels'],hz=['Next symbol','Steps 9–16']
options('scene',src);options('sample',['Position 50','Worst immediate error']);options('lag',hz);options('region',src.flatMap(s=>hz.map(h=>s+' · '+h)))
function draw(){
let d=R[n('seed')],a=d.data[n('scene')][n('sample')],h=n('lag'),i=n('region'),b=Math.floor(i/2),k=i%2
$('io').innerHTML='<p>Order for both visits · '+d.order.map(i=>src[i]).join(' → ')+'</p><p>Block '+a.t+', position '+a.j+'. The 32 most recent values were '+a.history.join(' ')+'. The next 16 were '+a.future.join(' ')+'.</p>'+signals([['Measured gains for lengths 1 through 32',a.w[h]]])+table(['Symbol','Target',...names],a.y[h].map((v,j)=>[j,F(v),...a.p[h].map(p=>F(p[j]))]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+'<h3>Whole visits</h3>'+table(['Visit',...names],[0,1].map(v=>[v?'Return':'First',...avg(R.map(x=>x.full[b][v][k])).map(F)]))+'<h3>Early return by slice</h3>'+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
