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
options('sample',['First','Worst Links relative to Tree'])
options('reference',['Links','Tree','Known'])
const names=['Links','Tree','All','Similar','Shuffle','Full','Wrong','Direct','Known']
function draw(){
let i=n('pair'),p=n('metric'),s=DATA.stats[0],r=DATA.rows[n('seed')],e=r.samples[2*i+n('sample')],b=e.site
$('signals').innerHTML='<p>Measured tick '+e.t+'. Forecast site '+(b+1)+' before its next reading is revealed. Best direction '+(1+e.true.indexOf(Math.max(...e.true)))+'.</p>'+signals([['Current',e.x[1][b]],['Hidden target',e.target]])+table(['Visible site','Selected','Actual reading','Reliability','Winning model'],e.visible.map((v,j)=>{let d=e.opts.map(a=>a[v].reduce((s,x,h)=>s+(x-e.seen[j][h])**2,0));return [v+1,e.peers[v]?'Yes':'No',V(e.seen[j]),F(e.gain[0][v]),1+d.indexOf(Math.min(...d))]}))+table(['Model','Prior share','Local prediction'],e.opts.map((a,j)=>[j+1,F(e.prob[b][j]),V(a[b])]))+table(['Method','Forecast','Direction','Regret'],names.map((l,j)=>[l,V(e.pred[j]),e.pick[j]+1,F(Math.max(...e.true)-e.true[e.pick[j]])]))+'<details><summary>All current inputs and beliefs</summary>'+table(['Site','Previous','Current','Model probabilities'],e.prob.map((a,j)=>[j+1,V(e.x[0][j]),V(e.x[1][j]),V(a)]))+'</details>'
$('summary').innerHTML=compare(s.cost[i][p],s.effects[n('reference')][i][p],names)
}
for(let id of ['seed','pair','sample','metric','reference'])$(id).onchange=draw;draw()
