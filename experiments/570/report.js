const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}
options('family',['Diffusion','Rotation']);options('size',['48 familiar','192 familiar']);options('seed',Array.from({length:12},(_,i)=>'World '+i))
const names=['Predict','Repeat','Known','Fixed','Idle']
options('method',names);options('sample',['First new press','After scarce period','Last new press','First familiar return'])
options('metric',['Same familiar buttons','New control','Familiar return','First half as many presses as new buttons']);$('metric').value='1'
options('reference',names.slice(0,4))
function show(){
let i=n('family')*2+n('size'),r=DATA.rows[i*12+n('seed')],s=DATA.stats[i],p=n('metric'),j=n('method'),e=r.paths[j].samples[n('sample')]
$('signals').innerHTML='<p>True delay '+r.lag+' ticks. Predict chose '+r.lags[0]+', Repeat chose '+r.lags[1]+'. At the final practice reading the measured change after decay was '+V(r.last.target)+'.</p>'+table(['Lag','Earlier press','Predict error so far','Repeat error so far','Final Predict forecast','Final Repeat forecast'],r.last.buttons.map((a,b)=>[b+1,a,F(r.loss[0][b]),F(r.loss[1][b]),V(r.last.fore[0][b]),V(r.last.fore[1][b])]))+'<p>Control tick '+e.h+', preceding presses from oldest to newest '+e.history.join(', ')+'. Chosen signed press '+e.action+'. Idle sends no press and displays the current observation. Bars use separate scales.</p>'+signals([['Noisy level',e.level],['Target at arrival',e.goal],['Predicted early signal',e.early],['Predicted pulse',e.pulse],['True pulse',e.actual],['Forecast at assumed delay',e.out],['Actual state at true delay',e.truth]])+table(['Method','Delay','Choice','Forecast','Actual state'],r.paths.map((a,h)=>{let b=a.samples[n('sample')];return [names[h],r.lags[h]||'—',b.action,V(b.out),V(b.truth)]}))
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
for(let id of ['family','size','seed','sample','method','metric','reference'])$(id).onchange=show
show()
