const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))


options('pair',['Digits','Waves','Vectors','Digits onset','Waves onset','Vectors onset','Original groups','New groups onset','New groups','Return onset','Returned groups'])
options('metric',['Prediction error','Decision regret'])
options('sample',['First','Worst Grow relative to Tree'])
options('reference',['Grow','Tree','Committee'])
const names=['Grow','Tree','Open','Spatial','Committee','All','Local','Wrong','Copy']
function draw(){
let i=n('pair'),p=n('metric'),s=DATA.stats[0],r=DATA.rows[n('seed')],e=r.samples[2*i+n('sample')]
$('signals').innerHTML='<p>Measured tick '+e.t+', site '+(e.site+1)+'. Selected sites '+e.peers.flatMap((v,b)=>v?[b+1]:[]).join(', ')+'. Best direction '+(1+e.true.indexOf(Math.max(...e.true)))+'.</p>'+signals([['Current reading',e.x[4][e.site]],['True next',e.target]])+table(['Method','Forecast','Direction','Regret'],names.map((l,j)=>[l,V(e.pred[j]),e.pick[j]+1,F(Math.max(...e.true)-e.true[e.pick[j]])]))+table(['Correction','Proposed change','Weight now','Mean weight here'],['Grow','All','Local','Wrong','Committee'].map((l,j)=>[l,V(e.corr[j]),F(e.gate[j]),F(r.means[i][j])]))+'<details><summary>Recent readings and selected summaries</summary>'+e.x.map((v,j)=>table(['Tick '+(e.t-4+j),'Reading'],v.map((x,b)=>[b+1,V(x)]))).join('')+table(['Site','Combined summary'],e.code.map((x,b)=>[b+1,V(x)]))+'</details>'
$('summary').innerHTML=compare(s.cost[i][p],s.effects[n('reference')][i][p],names)
}
for(let id of ['seed','pair','sample','metric','reference'])$(id).onchange=draw;draw()
