const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}


const R=DATA.rows[0], names=['Translate','Prior','All','Wrong','Direct','Marginal','Transition']
options('case',['Prose · first','Prose · largest harm from translation','Code · first','Code · largest harm from translation'])
options('src',['Prose','Code'])
options('period',['Later visits pooled','First visit',...Array.from({length:12},(_,i)=>'Later window '+(i+1))])
function draw(){
let a=R.samples[n('case')],d=n('src'),k=n('period'),s=k?R.windows[d][k-1]:R.cost[d]
$('scores').innerHTML=table(['Reader','Squared error','Bit error','Exact byte matches'],names.map((v,i)=>[v,F(s[0][i]),F(s[1][i]),F(1-s[2][i])]))
let p=a.pred
$('io').innerHTML='<p>Step '+a.t+', position '+a.site+' (0–7). Previous bytes '+a.prev.join(' ')+'. Visible position → byte → winning choice '+a.visible.map((v,i)=>v+' → '+a.seen[i]+' → '+a.received[i]).join(', ')+'. Target byte '+a.target+'. Outputs converted back to bit coordinates. Nonnegative means one.</p>'+table(['Model','Eight outputs','Byte'],names.map((v,i)=>[v,V(p[i]),parseInt(p[i].map(x=>+(x>=0)).join(''),2)]))+signals([['Target',a.bits],['Translate',p[0]],['Direct',p[4]]])+'<p>Each chart scales independently. Green is positive. Orange is negative.</p>'+table(['Private choice','Weight','Forecast'],a.opts.map((v,i)=>[i,F(a.prob[i]),V(v)]))
}
for(let id of ['case','src','period'])$(id).onchange=draw
draw()
