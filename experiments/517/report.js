const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const S=DATA.stats,K=['Bank','Recent','Short','Pool','View','Raw','Stored','Truth'],F=x=>x.toFixed(3),V=a=>a.map(F).join(' ')
options('seed',DATA.rows.map(r=>'World '+r.seed));options('sample',['Familiar','First swap','Return','Setback']);options('phase',['Early first swap','Full first swap','Early second swap','Early return','Late training','Fifth rule'])
function draw(){
const e=DATA.rows[$('seed').value].samples[$('sample').value],p=$('phase').value
$('io').innerHTML='<p>Step '+e.t+' · rule '+e.rule+' · view '+e.view+' · memory '+e.info.selected+'</p>'+table(['Command','Settings'],e.commands.map((v,i)=>[['Reference','A','B'][i],V(v)]))+table(['Predictor','A squared','B squared','Choice','Similarity'],K.map((k,j)=>[k,...e.dist[j].map(F),e.dist[j][0]<=e.dist[j][1]?'A':'B',F(e.out[j])]))+'<p>Similarity inputs '+V(e.x)+' and '+V(e.z)+'. Observed similarity '+F(e.target)+'.</p>'+table(['Fit','Response to first input','Measured'],['recent','short','raw'].map(k=>[k,V(e[k]),V(e.actual)]))+'<details><summary>32 training pairs and retrieval scores</summary><p>Memory errors, lower is better. '+V(e.info.err)+'</p>'+table(['Command','Response'],e.history.map((v,i)=>[V(v),V(e.responses[i])]))+'</details>'
$('stats').innerHTML=table(['Model','Correct %','Bank lead','95% interval','Wins /24','Worst','World','Similarity error'],K.map((k,j)=>{let [m,l,h,n,w,b]=S.effects[p][j],v=S.acc[p][j];return [k,'<meter value="'+v+'"></meter> '+F(100*v),...(j?[F(m),F(l)+' to '+F(h),n,F(w),b]:['base','—','—','—','—']),F(S.cost[p][j])]}))
}
for(const id of ['seed','sample','phase'])$(id).onchange=draw
draw()
