const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const S=DATA.stats,K=['Shared','Local','Guided','Generic','Common','Oracle','Half','Local 8','Local 32','Guided 8','Guided 32'],F=x=>x.toFixed(3),V=a=>a.map(F).join(' ')
options('seed',DATA.rows.map(r=>'World '+r.seed));options('sample',['First swap','Return','Fifth rule','Setback']);options('phase',['Early first swap','Full first swap','Early second swap','Early return','Late training','Fifth rule'])
function draw(){
const e=DATA.rows[$('seed').value].samples[$('sample').value],p=$('phase').value
$('io').innerHTML='<p>Step '+e.t+' · command '+V(e.x)+'</p>'+table(['Predictor','Forecast','Actual'],K.map((k,j)=>[k,V(e.out[j]),V(e.target)]))+table(['Fit','Eight pairs','32 pairs','Measured'],['Local','Guided','Common','Stored'].map((k,j)=>[k,V(e.fits[0][j]),V(e.fits[1][j]),V(e.target)]))+table(['Mixture','Features','Second share','Forecast'],['Local','Guided','Common','Stored','Shared','Generic','Oracle'].map((k,j)=>[k,V(e.features[j]),F(e.w[j]),V(j===3?e.fits[0][3].map((v,i)=>v+e.w[3]*(e.fits[1][3][i]-v)):e.out[K.indexOf(k)])]))+'<details><summary>Recent pairs and retrieved matrix</summary>'+table(['Command','Reading'],e.commands.map((v,i)=>[V(v),V(e.history[i])]))+table(['Row','Relationships'],e.prior.map((v,i)=>[i,V(v)]))+'</details>'
const max=Math.max(...S.cost[p])
$('stats').innerHTML=table(['Model','Error','Saved %','95% interval','Wins /24','Worst','World'],K.map((k,j)=>{let [m,l,h,n,w,b]=S.effects[p][j],v=S.cost[p][j];return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(j?[F(m),F(l)+' to '+F(h),n,F(w),b]:['base','—','—','—','—'])]}))
}
for(const id of ['seed','sample','phase'])$(id).onchange=draw
draw()
