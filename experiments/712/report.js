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
const names=['Return','Own','Lifetime','Slope','Fixed','Off','Known'],ph=['First A','First B','Neither','A returns','B returns'],width=['8 candidates','32 candidates']
options('scene',width);options('sample',['Late example','Worst Return error']);options('lag',ph);options('region',width.flatMap(t=>['Receiver · active','Relay · active',...ph.map(v=>'Receiver · '+v),...ph.map(v=>'Relay · '+v)].map(v=>t+' · '+v)))
function link(v){return v==-1?'Silent':v}
function draw(){
let r=R[n('seed')].data[n('scene')],h=n('lag'),a=r.data[h][n('sample')],i=n('region'),l=Math.floor(i/12)
let strip=j=>'<svg viewBox="0 0 480 16" role="img" aria-label="Route use across the period">'+r.route[h].map((row,t)=>'<rect x="'+5*t+'" width="5" height="16" fill="'+(row[j]==-1?'#c8cfda':row[j]==a.target?'#008576':'#b85c33')+'"/>').join('')+'</svg>'
$('io').innerHTML='<p>Green marks the useful route, gray silence and orange another route. During Neither, gray is correct. Each strip covers 96 blocks, excluding probes.</p>'+[0,1,2,3].map(j=>names[j]+strip(j)).join('')+'<p>Block '+a.t+', episode '+a.u+'. Receiver needs '+link(a.target)+', relay needs '+a.local+'. Their context signs are '+a.sign.join(' and ')+'.</p>'+table(['Method','Channel','Four readings','Receiver forecast','Actual','Relay forecast','Actual'],names.map((s,j)=>[s,link(a.ix[j]),a.ix[j]<0?'—':V(a.raw[a.ix[j]]),F(a.p[j][0]),F(a.y[0]),F(a.p[j][1]),F(a.y[1])]))+'<details><summary>Learned coefficients on the selected link</summary>'+table(['Method','Receiver','Relay'],names.map((s,j)=>[s,...a.w[j].map(F)]))+'</details>'
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+'<h3>Route behavior at this width</h3><p>Correct fraction in the last 32 blocks, including silence when appropriate. Delay counts blocks before four correct choices in a row, with 96 for never. Paid fraction includes exploration.</p>'+table(['Period','Statistic',...names],ph.flatMap((s,k)=>['late','delay','paid'].map(key=>[s,key,...avg(R.map(x=>x.data[l][key][k])).map(F)])))+table(['World',...names],v.map((row,j)=>[j,...row.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
