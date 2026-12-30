const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}
options('family',['Diffusion','Rotation']);options('size',['48 familiar','192 familiar']);options('seed',Array.from({length:12},(_,i)=>'World '+i))
const names=['Budget','Greedy','Survey','Blind','Direct','Ideal','Idle']
options('sample',['First new press','End of scarce period','Worst new press per method','First familiar return'])
options('method',names);$('method').value='1'
options('period',['First half as many presses as new buttons','Entire new visit','Last third of new visit','Familiar return']);$('period').value='1'
options('reference',['Budget','Greedy','Survey','Ideal']);$('reference').value='1'
function show(){
let i=n('family')*2+n('size'),r=DATA.rows[i*12+n('seed')],s=DATA.stats[i],p=n('period'),j=n('method'),e=r.samples[j][n('sample')]
$('signals').innerHTML='<p>Tick '+e.h+' from the end of practice. The seven signed presses still in transit are '+e.pending.join(', ')+'. Chosen press '+e.action+'. Zero means no press. Bars use separate scales.</p>'+signals([['State now',e.state],['Target in eight ticks',e.goal],['Prediction before adding this press',e.base],['Predicted effect of press',e.pulse],['Actual effect of press',e.actual],['Predicted state',e.out],['Actual state',e.truth]])+table(['Policy','Tick','Press','Predicted state','Actual state'],r.samples.map((a,h)=>{let b=a[n('sample')];return [names[h],b.h,b.action,V(b.out),V(b.truth)]}))
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)+table(['Policy','Distinct buttons used in period'],s.fraction[p].map((v,h)=>[names[h],(100*v).toFixed(1)+'%']))
}
for(let id of ['seed','size','family','period','sample','method','reference'])$(id).onchange=show
show()
