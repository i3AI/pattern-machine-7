const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))


options('pair',['Original groups','Regrouping onset','Regrouped','Return onset','Returned','Early test'])
$('pair').value='2'
options('metric',['Prediction error','Decision regret'])
options('sample',['First','Worst Translate relative to Prior'])
options('sender',['First','Second','Third','Fourth'])
options('reference',['Translate','Prior','Label'])
const names=['Translate','Prior','Index','Direct','All','Wrong','Known','Label']
function draw(){
let i=n('pair'),p=n('metric'),s=DATA.stats[0],e=DATA.rows[n('seed')].samples[2*i+n('sample')],b=e.site,h=n('sender'),v=e.visible[h]
let values=e.opts[v].map(a=>a.reduce((s,x,j)=>s+(x-e.seen[h][j])**2,0)),j=values.indexOf(Math.min(...values)),row=e.tables[h][j],sum=row.reduce((s,x)=>s+x,1)
$('signals').innerHTML='<p>Measured tick '+e.t+'. Target site '+(b+1)+'. Selected peers '+e.peers.flatMap((a,j)=>a?[j+1]:[]).join(', ')+'. Best direction '+(1+e.true.indexOf(Math.max(...e.true)))+'.</p>'+signals([['Current target input',e.x[1][b]],['Correct hidden outcome',e.target],['Sender '+(v+1)+' input',e.x[1][v]],['Sender actual outcome',e.seen[h]]])+'<p>Sender winner '+(j+1)+'. '+(e.peers[v]?'Selected':'Outside selected group')+'. The translation column gives the receiver probabilities associated with this sender winner. Rows 7 and 8 copy or continue motion.</p>'+table(['Local number','Sender forecast','Receiver forecast','Receiver prior','Translation'],row.map((x,l)=>[l+1,V(e.opts[v][l]),V(e.opts[b][l]),F(e.prob[b][l]),F((x+.125)/sum)]))+table(['Method','Forecast','Direction','Regret'],names.map((l,j)=>[l,V(e.pred[j]),e.pick[j]+1,F(Math.max(...e.true)-e.true[e.pick[j]])]))+'<details><summary>All visible answers</summary>'+table(['Site','Answer'],e.visible.map((v,j)=>[v+1,V(e.seen[j])]))+'</details>'
$('summary').innerHTML=compare(s.cost[i][p],s.effects[n('reference')][i][p],names)
}
for(let id of ['seed','pair','sample','metric','reference','sender'])$(id).onchange=draw;draw()
