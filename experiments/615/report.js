const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))


options('pair',['Before interruption','First 64 back','Recovered','Group change','Final groups','Digits','Waves','Vectors','Digit onset','Wave onset','Vector onset','Earlier mixed stream'])
$('pair').value='1'
options('metric',['Prediction error','Decision regret'])
options('sample',['First','Worst Translate relative to Prior'])
options('reference',['Translate','Prior','Isolated'])
const names=['Translate','Prior','All','Wrong','Isolated','Isolated prior','Copy']
function draw(){
let i=n('pair'),p=n('metric'),s=DATA.stats[0],r=DATA.rows[n('seed')],e=r.samples[2*i+n('sample')],b=e.site
$('signals').innerHTML='<p>Measured tick '+e.t+'. Target site '+(b+1)+'. Selected peers '+e.peers.flatMap((a,j)=>a?[j+1]:[]).join(', ')+'. Correct direction '+(1+e.true.indexOf(Math.max(...e.true)))+'.</p>'+signals([['Previous input',e.x[0][b]],['Current input',e.x[1][b]],['Correct hidden outcome',e.target]])+table(['Visible site','Input','Answer','Winner'],e.visible.map((v,h)=>{let ds=e.opts[v].map(a=>a.reduce((s,x,j)=>s+(x-e.seen[h][j])**2,0));return [v+1,V(e.x[1][v]),V(e.seen[h]),ds.indexOf(Math.min(...ds))+1]}))+table(['Model','Continuous prediction','Prior','Isolated prediction','Prior'],e.opts[b].map((x,j)=>[j+1,V(x),F(e.prob[b][j]),V(e.other[j]),F(e.isolated[j])]))+table(['Method','Forecast','Direction','Regret'],names.map((l,j)=>[l,V(e.pred[j]),e.pick[j]+1,F(Math.max(...e.true)-e.true[e.pick[j]])]))+'<p>Average error of the best available local option in hindsight for this world and period. Continuous '+F(r.best[i][0])+', isolated '+F(r.best[i][1])+'.</p>'
$('summary').innerHTML=compare(s.cost[i][p],s.effects[n('reference')][i][p],names)
}
for(let id of ['seed','pair','sample','metric','reference'])$(id).onchange=draw;draw()
