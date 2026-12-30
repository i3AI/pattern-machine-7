const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

options('pair',['Groups before','Groups returned','Digits','Waves','Vectors','Digits returned','Waves returned','Vectors returned'])
options('metric',['Log cost error','Excess observation error'])
options('sample',['First','Worst Repeat relative to Histogram'])
options('reference',['Repeat','Histogram','Last'])
const names=['Repeat','Raw','Histogram','Last','Simple','Stay','Mean']
function draw(){
let i=n('pair'),p=n('metric'),s=DATA.stats[0],r=DATA.rows[n('seed')],e=r.samples[2*i+n('sample')],best=Math.min(...e.target)
$('signals').innerHTML='<p>Measured tick '+e.t+', site '+(e.site+1)+'. Previous winners '+e.win.map(x=>x+1).join(', ')+'. Best upcoming model '+(e.target.indexOf(best)+1)+'.</p>'+signals([['Completed shares',e.state[2]],['Repeat prediction',e.state[0]],['True upcoming log costs',e.target.map(Math.log1p)]])+table(['Method','Estimated log costs','Model','Excess error'],names.map((l,j)=>[l,V(e.pred[j]),e.pick[j]+1,F(e.target[e.pick[j]]-best)]))+table(['Input to cost readout','Values'],e.state.map((a,j)=>[names[j],V(a)]))+table(['Tick','Observation','Actual errors by model'],e.x.concat(e.future).map((a,j)=>[e.t+j-3,V(a),j<4?'Previous interval':V(e.errors[j-4])]))
$('summary').innerHTML=compare(s.cost[i][p],s.effects[n('reference')][i][p],names)
}
for(let id of ['seed','pair','sample','metric','reference'])$(id).onchange=draw;draw()
