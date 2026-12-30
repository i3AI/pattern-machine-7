const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}
options('family',['Shared causes','Separate causes']);options('size',['12 per group','48 per group']);options('seed',Array.from({length:12},(_,i)=>'World '+i))
const names=['Arrival','Direct','Isolated','Broken','Ideal']
options('method',names);options('sample',['Last in first group','First cross','Later cross','First return'])
options('metric',['Cross pulse one','Cross pulse two','Original pulse one at return','Original pulse two at return','Late original control','Second group control','Cross control','Return','Lifetime','Cross second control']);$('metric').value='6'
options('reference',names)
function decode(v,n){
let b=Math.floor(v/4),d=n*(n-1)/2,i=0,j=0
if(b>=2*d){b-=2*d;i=Math.floor(b/n);j=n+b%n}
else{let offset=b>=d?n:0;b%=d;while(b>=n-i-1){b-=n-i-1;i++}j=i+1+b+offset;i+=offset}
return [(i+1)*(v%4<2?1:-1),(j+1)*(v%2? -1:1)].join(', ')
}
function show(){
let i=n('family')*2+n('size'),r=DATA.rows[i*12+n('seed')],s=DATA.stats[i],p=n('metric'),j=n('method'),e=r.paths[j].samples[n('sample')]
$('signals').innerHTML='<p>Tick '+e.t+', preceding pairs ('+e.pending.map(v=>decode(v,r.n)).join(') (')+'), chosen signed motors '+e.action.join(', ')+'. Each plot has its own scale.</p>'+signals([['State',e.state],['Goal',e.goal],...(e.early.length?[['Predicted early readings',e.early],['True early signal',e.earlyTarget]]:[]),['Predicted late pulse',e.pulse],['True late pulse',e.actual],['Predicted levels',e.out],['Actual levels',e.truth]])+table(['Method','Pair','Predicted levels','Actual levels'],r.paths.map((a,h)=>{let b=a.samples[n('sample')];return [names[h],b.action.join(', '),V(b.out),V(b.truth)]}))
let [m,l,u,w,v,k]=s.matched
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)+'<p>On the identical history, Direct minus Arrival for cross pulse two was '+F(m)+' (95% interval '+F(l)+' to '+F(u)+'). Arrival won '+w+' worlds. Smallest difference '+F(v)+' in world '+k+'.</p>'
}
for(let id of ['family','size','seed','sample','method','metric','reference'])$(id).onchange=show
show()
