const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))


const names=['Upper','Stay','Neighbor','Evidence','Count','Tagged','Pooled','Recent','Copy']
options('event',['Initial skills','First return','Late cycles','Staggered cycles','Random switches'])
$('event').value='3'
options('sample',['First site','Worst first step relative to Tagged'])
options('pair',['First','Fourth','Fifth'])
options('metric',['Mean squared error','Decision regret'])
options('reference',['Upper','Tagged','Pooled'])
function draw(){
let i=n('event'),p=n('pair'),j=n('metric'),s=DATA.stats[0],e=DATA.rows[n('seed')].samples[2*i+n('sample')]
$('signals').innerHTML='<p>Measured interval '+e.t+', site '+(e.site+1)+'. Previous map '+(e.ids[0]+1)+', forecast '+(e.ids[1]+1)+', after four readings '+(e.ids[2]+1)+', assigned at end '+(e.ids[3]+1)+'. Best direction '+(1+e.truth[p].indexOf(Math.max(...e.truth[p])))+'.</p>'+signals([['Input vector',e.x[0]],['Upper scores by map',e.prior],...(p===2?e.x.slice(1).map((v,h)=>['New reading '+(h+1),v]):[]),['Correct target',e.target[p]]])+table(['Model','Forecast vector','Direction','Regret'],names.map((name,h)=>[name,V(e.pred[p][h]),1+e.pick[p][h],F(Math.max(...e.truth[p])-e.truth[p][e.pick[p][h]])]))
$('summary').innerHTML=compare(s.cost[i][p][j],s.effects[n('reference')][i][p][j],names)
}
for(let id of ['seed','event','pair','sample','metric','reference'])$(id).onchange=draw;draw()
