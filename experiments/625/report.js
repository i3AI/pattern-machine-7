const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}


const R=DATA.rows,regions=['Changing groups · recovery','Original groups · return','Digit patches','Waves','Other vectors']
const avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
const lives=Array.from({length:12},(_,i)=>'Life '+i)
options('life',lives)

options('region',[...regions,'Prose','Code'])
options('sample',['First interval','Largest Pair penalty versus Prior'])
const arms=['Pair','Source','Random']
options('arm',arms)
function draw(){
const i=n('region'),h=n('arm'),r=R[n('life')],a=r.samples[2*i+n('sample')],j=a.targets[0],q=a.allowed.indexOf(a.pick[h]),b=R.map(x=>x.cost[i]),all=avg(b)
$('io').innerHTML='<p>Interval '+a.i+', targets '+a.targets.join(', ')+'. Scores estimate benefit. Random has no score. Larger is better.</p>'+table(['Policy',...a.allowed.map(s=>'Site '+s),'Choice','Actual error'],arms.map((v,l)=>[v,...a.scores[l].map(x=>l===2?'—':F(x)),a.pick[l],F(a.loss[l])]))+'<p>First step at target '+j+'. Previous reading '+V(a.x[j])+'. Site '+a.pick[h]+' sent '+V(a.y[a.pick[h]])+'. Weights on the two corrections '+V(a.weights[h][0])+'.</p>'+signals([['Private prediction',a.prior[0]],['Translation adjustment',a.correction[q][0]],['Two-number message adjustment',a.correction[q][1]],['Combined prediction',a.forecast[h][0][q]],['Answer',a.y[j]]])+'<p>Green is positive, orange negative. Plots scale independently.</p>'+table(['Private candidate','Weight','Output'],a.opts.map((v,l)=>[l,F(a.prob[l]),V(v)]))+table(['Target','Prior error','Chosen error over eight steps'],a.targets.map((v,l)=>[v,F(a.base[l]),F(a.cost[h][l][q])]))
$('scores').innerHTML='<p>'+r.count[i]+' withheld intervals in selected life. Number of times each site was chosen by '+arms[h]+' in site order (0–7) is '+r.use[i][h].join(', ')+'.</p>'+table(['Policy','Actual','Uniform on own state','Best in hindsight','Prior'],arms.map((v,l)=>[v,F(all[l]),F(all[l+4]),F(all[l+7]),F(all[3])]))+table(['Comparison','Pair wins /12'],['Source','Random','Prior','Uniform on Pair state'].map((v,l)=>[v,b.filter(x=>x[0]<x[l+1]).length]))+table(['Life',...arms,'Prior','Uniform on Pair state'],b.map((x,l)=>[l,...x.slice(0,5).map(F)]))
}
for(let id of ['region','life','arm','sample'])$(id).onchange=draw
draw()
