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

const arms=['Predict','Split','Sensory','Single']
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
$('io').innerHTML='<p>Step '+a.t+', hidden site '+a.j+'. Previous input '+V(a.prev[a.j])+'. '+(h==3?'One set available.':'Set chosen at each internal position before local relabeling (0 or 1) '+a.route.join(' ')+'.')+' Each learner shows the hidden site where Adaptive lost most relative to Prior or helped least. Sites can differ.</p>'+table(['Visible site','Previous reading','New reading'],a.v.map((v,l)=>[v,V(a.prev[v]),V(a.seen[l])]))+signals([['Answer',a.target],['Adaptive',p[0]]])+'<p>Green is positive and orange is negative. Each row scales independently.</p>'+table(['Output','Forecast','Error'],names.map((v,l)=>[v,V(p[l]),F(p[l].reduce((s,x,j)=>s+(x-a.target[j])**2,0)/8)]))+table(['Displayed candidate','Weight','Output'],a.opts.map((x,l)=>[l==6?'Copy':l==7?'Trend':'Map '+l,F(a.prob[l]),V(x)]))
const mixed=R.filter(r=>r.insert),plain=R.filter(r=>!r.insert)
const means=(rs,j,l)=>avg(rs.map(r=>r.cost[j][l]))
let rows=arms.map((v,j)=>{let x=means(mixed,j,i),y=i<6?means(plain,j,i):null;return [v,...x.slice(0,3).map(F),j==3?'—':F(x[3]),y?F(y[0]):'—',y?F(x[0]/y[0]):'—',mixed.filter(r=>r.cost[j][i][0]<r.cost[j][i][1]).length]})
$('scores').innerHTML='<h3>'+periods[i]+' · across twelve lives</h3>'+table(['Learner','Adaptive','Prior','Closest','Set 2 share','Uninterrupted Adaptive','Ratio','Adaptive wins vs Prior'],rows)+'<h3>Interrupted error by life</h3>'+table(['Life',...arms],mixed.map(r=>[r.k,...r.cost.map(x=>F(x[i][0]))]))+'<h3>'+arms[h]+' · retention by period</h3><p>Ratios compare interrupted error with uninterrupted performance. Ratios above 1.10 miss the retention criterion.</p>'+table(['Period','Adaptive vs own','Prior vs own','Adaptive vs Single','Prior vs Single'],periods.slice(0,6).map((v,l)=>{let x=means(mixed,h,l),y=means(plain,h,l),z=means(plain,3,l);return [v,F(x[0]/y[0]),F(x[1]/y[1]),F(x[0]/z[0]),F(x[1]/z[1])]}))
}
for(let id of ['life','sample','arm','region','history'])$(id).onchange=draw
draw()
const diagnostic=[[[0.05315485530518651,0.053150604219636445,0],[0.05025651062652329,0.05025192143501234,0],[0.3161859965321119,0.2803484258391049,0.1793193717277487],[0.0068708713564756985,0.006504370609985614,0.13645287958115182],[0.048311080938789164,0.04594627842099526,0.002617801047120419],[0.09383067317153515,0.05407376798989284,0.05859375]],[[0.08280858420430562,0.053150604219636445,0.2619512648809523],[0.06633773183569655,0.05025192143501234,0.26560329861111076],[0.3058740102336144,0.2803484258391049,0.5920593368237341],[0.0067315855777262635,0.006504370609985614,0.49165575916230314],[0.09619015009090294,0.04594627842099526,0.25701716114019807],[0.15524494125149685,0.05407376798989284,0.41601562500000017]],[[0.09010669588041711,0.07520106542717726,0.6554129464285714],[0.0656669368254983,0.06311118147934582,0.6494791666666667],[0.3094837812222179,0.28260540945419504,0.5850785340314136],[0.006811188362683533,0.0062973147959562254,0.5],[0.07878452314813991,0.0553225252469522,0.45658813263525305],[0.10288844329451881,0.1019196112430076,0.904296875]],[[0.06200768590108634,0.061997109153105086,0],[0.05534538576536826,0.05534538576536826,0],[0.23210764412082957,0.21071726947202354,0.3403141361256545],[0.010451364373802549,0.010021831767809273,0.33049738219895286],[0.05741547308568092,0.05118434911499836,0.007198952879581152],[0.12831562751079578,0.06499670156404129,0.1015625]],[[0.09502014006606709,0.061997109153105086,0.3123139880952381],[0.07898918054956569,0.05534538576536826,0.3289279513888882],[0.23211324117866095,0.21071726947202354,0.6603403141361267],[0.010347361924194906,0.010021831767809273,0.5078534031413613],[0.118895569694416,0.05118434911499836,0.2972294938917978],[0.22126777624806115,0.06499670156404129,0.5276692708333334]],[[0.11412491176249392,0.11380676631087452,0.875],[0.09070641622112899,0.08898522289278055,0.8651041666666667],[0.2245683915476363,0.20501093457832073,0.7408376963350786],[0.010333729413571453,0.009730283511249436,0.8586387434554974],[0.08053255165591056,0.07588373708737545,0.8043193717277487],[0.12200440868338805,0.11979772046488711,0.916015625]]]
function showDiagnostic(){
let i=n('region')
$('diagnose').innerHTML=i>=6?'Choose a mixed period above to see this check.':table(['Life','Learner','Closest displayed','Closest in storage','Missed reduction'],diagnostic.map((row,j)=>[j<3?0:11,arms[j%3],F(row[i][0]),F(row[i][1]),F(row[i][0]-row[i][1])]))
}
$('region').onchange=()=>{draw();showDiagnostic()}
showDiagnostic()
