const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}
options('size',['16 inputs','64 inputs']);options('seed',Array.from({length:12},(_,i)=>'World '+i))
options('window',['Late A','First 128 B','Late B','First 128 returning A','Final B','Withheld A pairs']);$('window').value='2'
options('metric',['Prediction error','Choice regret'])
options('sample',['First example','Largest error for main method'])
const names=['Consequence','Energy','Random','Known','Full','Zero']
options('reference',['Consequence','Energy','Known','Full'])
function show(){
let i=n('size'),r=DATA.rows[i*12+n('seed')],s=DATA.stats[i],z=n('window'),p=2*z+n('metric'),e=r.examples[2*z+n('sample')]
$('signals').innerHTML='<p>Tick '+e.t+'. Logged sign '+e.action+'. True effect for + is '+F(e.target)+'. '+(e.visible?'Measured signed outcome '+F(e.late)+'.':'Outcome withheld.')+'</p>'+signals([['Active input',e.x],['Instrument prediction',e.p],['Next reading',e.read],['Clean instrument signal',e.early],['Full past trace',e.v]])+table(['Method','Current','Earlier trace','Forecast','Choice','Regret'],names.map((l,j)=>[l,j<4?V(e.current[j]):j===4?'All 12':'—',j<4?V(e.past[j]):j===4?'All 12':'—',F(e.out[j]),e.out[j]>=0?'+':'−',F(Math.abs(e.target)-(e.out[j]>=0?1:-1)*e.target)]))+'<p>Fraction of the true signal space retained in this world at each switch.</p>'+table(['Tick',...names.slice(0,4)],r.overlap.map((a,j)=>[[1024,2048,2560][j],...a.map(F)]))
$('summary').innerHTML='<p>'+r.counts[z]+' cases in this world.</p>'+compare(s.cost[p],s.effects[n('reference')][p],names)
}
for(let id of ['size','seed','window','metric','sample','reference'])$(id).onchange=show
show()
