const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
function picture(label,values){
let cells=values.flat().map((v,i)=>{let n=Math.round(255*v);return n?'<rect x="'+(i%28)+'" y="'+Math.floor(i/28)+'" width="1" height="1" fill="rgb('+n+','+n+','+n+')"/>':''}).join('')
return '<figure style="margin:6px;width:142px"><svg style="width:140px;background:#000" viewBox="0 0 28 28" shape-rendering="crispEdges" role="img" aria-label="'+label+'">'+cells+'</svg><figcaption>'+label+'</figcaption></figure>'
}
const K=['Learned','Innovation','Surprise','Difference','Change','Uniform','NoLook','Best']
options('seed',DATA.rows.map(r=>'World '+r.seed));options('sample',['Straight','Turn','Largest missed gain']);options('phase',['Both','Straight','Turning']);options('base',K.map(k=>'Compare with '+k));$('base').value='5'
options('patch',['Learned choice',...Array.from({length:16},(_,i)=>'Patch '+i)])
function draw(){
const r=DATA.rows[$('seed').value],e=r.samples[$('sample').value],s=DATA.stats,p=Number($('phase').value),b=Number($('base').value),q=+$('patch').value,j=q?q-1:e.act[0]
const seen=e.history[5].map((v,y)=>v.map((x,i)=>Math.floor(y/7)*4+Math.floor(i/7)===j?e.actual[y][i]:x))
$('io').innerHTML='<p>Selected patch '+j+' · numbers run from 0 at top left to 15 at bottom right. The policy chose '+e.act[0]+'.</p><div style="display:flex;flex-wrap:wrap">'+picture('Before looking',e.history[5])+picture('After looking',seen)+picture('Actual next',e.target)+picture('Without looking · '+F(e.cost[6]),e.original)+picture('With patch '+j+' · '+F(e.loss[j]),e.outputs[j])+'</div>'+table(['Policy','Inspects','Next frame error'],K.map((k,i)=>[k,i<5?e.act[i]:i===7?e.loss.indexOf(Math.min(...e.loss)):i===6?'None':'Expected',F(e.cost[i])]))+'<details><summary>Inputs and forecasts before looking</summary><div style="display:flex;flex-wrap:wrap">'+e.history.slice(0,5).map((v,i)=>picture('Frame '+(e.t-5+i),v)).join('')+picture('Local forecast',e.info.local)+picture('Replay forecast',e.info.replay)+picture('True current',e.actual)+'</div>'+table(['Patch','Utility inputs','Estimated benefit','Measured benefit'],e.loss.map((v,i)=>[i,V(e.info.features[i]),F(e.info.scores[0][i]),F(784*(e.cost[6]-v))]))+'</details>'
const max=Math.max(...s.cost[p])
$('stats').innerHTML=table(['Policy','Error','Saved %','95% interval','Wins /12','Worst','World'],K.map((k,i)=>{let [m,l,h,n,w,u]=s.effects[p][i][b],v=s.cost[p][i];return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(i==b?['base','—','—','—','—']:[F(m),F(l)+' to '+F(h),n,F(w),u])]}))
}
for(const id of ['seed','sample','phase','base','patch'])$(id).onchange=draw
draw()
