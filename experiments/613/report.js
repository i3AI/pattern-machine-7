const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

options('pair',['Digits','Waves','Vectors','Digits onset','Waves onset','Vectors onset','Original groups','New groups onset','New groups','Return onset','Returned groups','First alternating test','First group test'])
$('pair').value='8'
options('metric',['Prediction error','Decision regret'])
options('sample',['First','Worst Grow relative to Prior'])
options('reference',['Grow','Fixed','Loaded'])
const names=['Grow','Prior','All','Wrong','Direct','Fixed','Fixed prior','Single','Single prior','Loaded','Loaded prior']
function draw(){
let i=n('pair'),p=n('metric'),s=DATA.stats[0],r=DATA.rows[n('seed')],e=r.samples[2*i+n('sample')],b=e.site,old=DATA.previous[n('seed')].samples[2*i]
$('signals').innerHTML='<p>Recorded tick '+e.t+', hidden site '+(b+1)+'. Best direction '+(1+e.true.indexOf(Math.max(...e.true)))+'.</p>'+signals([['Previous',e.x[0][b]],['Current',e.x[1][b]],['Hidden target',e.target]])+table(['Visible site','Answer','Partner'],e.visible.map((j,h)=>[j+1,V(e.seen[h]),e.peers[j]?'Yes':'No']))+table(['Method','Forecast','Direction','Regret'],e.pred.map((a,j)=>[names[j],V(a),e.pick[j]+1,F(Math.max(...e.true)-e.true[e.pick[j]])]))+e.gates.map((g,h)=>'<details><summary>'+['Grow','Fixed','Single'][h]+' predictions and number of wins in this period</summary>'+table(['Option','Weight','Prediction','Wins'],g.opts.map((a,j)=>[j<6?j+1:['Copy','Velocity'][j-6],F(g.prob[j]),V(a),r.diagnosis[i][h].wins[j]]).filter((v,j)=>j<g.n||j>=6))+'</details>').join('')+'<p>Loaded reference on the first example, tick '+old.t+', site '+(old.site+1)+'.</p>'+table(['Current','Prior','Revised','Target'],[[V(old.x[1][old.site]),V(old.pred[1]),V(old.pred[0]),V(old.target)]])
$('summary').innerHTML=compare(s.cost[i][p],s.effects[n('reference')][i][p],names)
}
for(let id of ['seed','pair','sample','metric','reference'])$(id).onchange=draw;draw()
