const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const K=['Repeat','Cumulative','Raw','Self','Fast','Direct'],F=x=>x.toFixed(3),V=a=>a.map(F).join(' ')
options('kind',['Motion','Binary']);options('seed',DATA.rows.slice(0,16).map(r=>'World '+r.seed));options('sample',['Linked','Independent','Restored','Setback']);options('phase',['Linked','Independent','Restored','Both linked periods']);options('part',['First eight after changes','All followers','Drivers','All sensors']);options('base',K.map(k=>'Compare with '+k));$('base').value='4';$('phase').value='3'
function draw(){
const d=Number($('kind').value),s=DATA.stats[d],e=DATA.rows[16*d+Number($('seed').value)].samples[$('sample').value],p=$('phase').value,a=$('part').value,b=$('base').value
$('io').innerHTML='<p>Step '+e.t+' · follower sensor '+e.sensor+' · input '+V(e.x)+'</p>'+table(['Model','Next forecast','Measured'],K.map((k,j)=>[k,V(e.out[j]),V(e.target)]))+table(['Slower fit','Input','Forecast','Next summary'],e.high.map((v,j)=>[K[j],V(j===2?e.raw:e.c),V(v),V(j===2?e.nextraw:e.nextc)]))+'<details><summary>Receiver on sensor '+e.sensor+'</summary>'+table(['Model','Constant, last and smoothed relative errors, disagreement','Fast','Returned','Share used','Output','Actual'],e.weights.map((w,j)=>[K[j],V(e.features[j][e.sensor]),...[e.out[4][e.sensor],e.sub[j][e.sensor],w[e.sensor],e.out[j][e.sensor],e.target[e.sensor]].map(F)]))+'</details>'
const max=Math.max(...s.cost[p][a])
$('stats').innerHTML='<p>'+s.counts[p][a]+' sensor readings</p>'+table(['Model','Error','Saved %','95% interval','Wins /16','Worst','World','Mean feedback share'],K.map((k,j)=>{let [m,l,h,n,w,u]=s.effects[p][a][j][b],v=s.cost[p][a][j];return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(j==b?['base','—','—','—','—']:[F(m),F(l)+' to '+F(h),n,F(w),u]),j<4?F(s.weights[p][a][j]):j==4?0:1]}))
}
for(const id of ['kind','seed','sample','phase','part','base'])$(id).onchange=draw
draw()
