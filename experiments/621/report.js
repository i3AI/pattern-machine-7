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

const arms=['Nothing','Dynamics','History','Dynamics + history','Communication','Dynamics + communication','History + communication','Everything']
options('arm',arms)
options('region',[...regions,'First 64 back'])
options('sample',['First step','Largest interruption penalty'])
const names=['Adaptive','Translate','Compact','Prior','Fixed']
function draw(){
const i=n('region'),k=n('life'),h=n('arm'),a=R[k].samples[2*i+n('sample')],p=a.pred[h],w=a.weights[h]
$('io').innerHTML='<p>Step '+a.t+' · hidden site '+a.j+' · last reading '+V(a.prev[a.j])+'. The hidden site with the largest interruption penalty at this step is shown.</p>'+table(['Early site','Previous reading','Visible reading'],a.v.map((v,l)=>[v,V(a.prev[v]),V(a.seen[l])]))+signals([['Answer',a.target],['Adaptive · '+arms[h],p[0]]])+'<p>Green means positive and orange means negative. Scales are independent. Weights on Translate, Compact and Prior are '+V([...w,1-w[0]-w[1]])+'.</p>'+table(['Output','Forecast','Error'],names.map((v,l)=>[v,V(p[l]),F(p[l].reduce((s,x,j)=>s+(x-a.target[j])**2,0)/8)]))+table(['Candidate','Prior weight','Predicted reading'],a.opts[h].map((x,l)=>[l==6?'Repeat':l==7?'Trend':'Map '+l,F(a.prob[h][l]),V(x)]))
let b=R.map(x=>x.cost[i]),c=arms.map((_,l)=>avg(b.map(x=>x[l]))),gap=c[0][0]-c[7][0]
$('scores').innerHTML=table(['Restored','Adaptive','Recovered','Wins /12','Prior','Closest candidate'],arms.map((v,l)=>[v,F(c[l][0]),l?((c[0][0]-c[l][0])/gap*100).toFixed(1)+'%':'—',l?b.filter(x=>x[l][0]<x[0][0]).length:'—',F(c[l][3]),F(c[l][5])]))+table(['Life · '+arms[h],...names,'Closest candidate'],b.map((x,l)=>[l,...x[h].map(F)]))
}
for(let id of ['life','sample','region','arm'])$(id).onchange=draw
draw()
