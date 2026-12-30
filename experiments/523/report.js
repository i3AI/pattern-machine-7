const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const K=['Learned','FastOnly','Innovation','Surprise','Disagreement','History','Uniform','Best','NoLook'],F=x=>x.toFixed(4),V=a=>a.map(F).join(' ')
options('kind',['Motion','Binary']);options('seed',DATA.rows.slice(0,16).map(r=>'World '+r.seed));options('sample',['First difference or fallback','Independent','Restored','Largest missed correction']);options('phase',['All scored steps','Linked','Independent','Restored','First 512 actions']);options('base',K.map(k=>'Compare with '+k));$('base').value='6'
function draw(){
const d=Number($('kind').value),s=DATA.stats[d],e=DATA.rows[16*d+Number($('seed').value)].samples[$('sample').value],p=$('phase').value,b=$('base').value
$('io').innerHTML='<p>Step '+e.t+' · '+(e.random?'random reserve':'policy choice')+'</p>'+table(['Sensor','Noisy','Fast','With feedback','Physical','Correction squared','Learned estimate','FastOnly estimate','History'],e.obs.map((v,i)=>[i,...[v,e.fast[i],e.ret[i],e.target[i],(v-e.target[i])**2,...e.scores.map(a=>a[i])].map(F)]))+table(['Policy','Looks at','After inspection','Mean squared error'],K.map((k,j)=>[k,e.act[j]<0?'none':e.act[j],V(e.obs.map((v,i)=>i==e.act[j]?e.target[i]:v)),F(e.cost[j])]))+'<details><summary>Predictor inputs, outputs and value features</summary><p>Fast input '+V(e.prev)+'. Both predictors learn from noisy targets '+V(e.obs)+'.</p><p>Slow input '+V(e.code)+' · forecast '+V(e.high)+' · next code '+(e.nextc?V(e.nextc):'unavailable at end')+'</p>'+table(['Sensor','Mixture inputs','Returned prediction','Share','Value inputs'],e.w.map((v,i)=>[i,V(e.z[i]),F(e.sub[i]),F(v),V(e.features[i])]))+'</details>'
const max=Math.max(...s.cost[p])
$('stats').innerHTML=table(['Policy','Error','Saved %','95% interval','Wins /16','Worst','World','Different choice %','Error removed %'],K.map((k,j)=>{let [m,l,h,n,w,u]=s.effects[p][j][b],v=s.cost[p][j];return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(j==b?['base','—','—','—','—']:[F(m),F(l)+' to '+F(h),n,F(w),u]),F(100*s.diff[p][j]),F(100*(1-v/s.cost[p][8]))]}))
}
for(const id of ['kind','seed','sample','phase','base'])$(id).onchange=draw
draw()
