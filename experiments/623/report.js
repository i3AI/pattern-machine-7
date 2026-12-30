const single=[[0.04470364710223449, 0.11135190069340271], [0.04539775644793737, 0.10773253134590736], [0.41263117038148467, 0.4066086392509947], [0.00940281237256881, 0.00963581211386399], [0.06963335241488645, 0.1789301336247087], [0.06201985002757018, 0.12040796891082862]]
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

const arms=['Agree','Thinned','Open']
const periods=[...regions,'First 64 back','Prose · second','Code · second','Prose · first','Code · first']
options('arm',arms)
options('history',['Interrupted','Uninterrupted'])
options('region',periods)
options('sample',['First step','Largest Adaptive penalty versus Prior per learner'])
const names=['Adaptive','Translate','Compact','Prior','Fixed']
function draw(){
let i=n('region'),h=n('arm'),u=i>=6?0:n('history'),k=n('life'),row=R[2*k+1-u]
$('history').disabled=i>=6
let a=row.samples[h][2*i+n('sample')],p=a.pred
$('io').innerHTML='<p>Step '+a.t+', hidden site '+a.j+'. Previous input '+V(a.prev[a.j])+'. '+('Before the answer, set '+a.route[0]+' was preferred. After it, the closest transformation was in set '+a.route[4]+' and recent evidence favored set '+a.route[5]+'. '+(a.route[1]?'This site qualified. ':'It did not qualify. ')+(a.route[2]?'It trained the transformation.':'It skipped training the transformation.'))+' Each learner shows the hidden site where Adaptive lost most relative to Prior or helped least. Sites can differ.</p>'+table(['Visible site','Previous reading','New reading'],a.v.map((v,l)=>[v,V(a.prev[v]),V(a.seen[l])]))+signals([['Answer',a.target],['Adaptive',p[0]]])+'<p>Green is positive and orange is negative. Each row scales independently.</p>'+table(['Output','Forecast','Error'],names.map((v,l)=>[v,V(p[l]),F(p[l].reduce((s,x,j)=>s+(x-a.target[j])**2,0)/8)]))+table(['Displayed candidate','Weight','Output'],a.opts.map((x,l)=>[l==6?'Copy':l==7?'Trend':'Map '+l,F(a.prob[l]),V(x)]))
const mixed=R.filter(r=>r.insert),plain=R.filter(r=>!r.insert)
const means=(rs,j,l)=>avg(rs.map(r=>r.cost[j][l]))
let rows=arms.map((v,j)=>{let x=means(mixed,j,i),y=i<6?means(plain,j,i):null;return [v,...x.slice(0,3).map(F),F(x[3]),F(x[4]),F(x[5]),F(x[6]),y?F(y[0]):'—',y?F(x[0]/y[0]):'—',mixed.filter(r=>r.cost[j][i][0]<r.cost[j][i][1]).length]})
$('scores').innerHTML='<h3>'+periods[i]+' · across twelve lives</h3>'+table(['Learner','Adaptive','Prior','Closest','Set 1 share (0 or 1)','Eligible','Trained','Changed set','Uninterrupted Adaptive','Ratio','Adaptive wins vs Prior'],rows)+'<h3>Interrupted error by life</h3>'+table(['Life',...arms],mixed.map(r=>[r.k,...r.cost.map(x=>F(x[i][0]))]))+'<h3>'+arms[h]+' · retention by period</h3><p>Ratios compare interrupted error with uninterrupted performance. Ratios above 1.10 miss the retention criterion.</p>'+table(['Period','Adaptive vs own','Prior vs own','Adaptive vs Single','Prior vs Single'],periods.slice(0,6).map((v,l)=>{let x=means(mixed,h,l),y=means(plain,h,l),z=single[l];return [v,F(x[0]/y[0]),F(x[1]/y[1]),F(x[0]/z[0]),F(x[1]/z[1])]}))
}
for(let id of ['life','sample','arm','region','history'])$(id).onchange=draw
draw()
