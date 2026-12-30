const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const S=DATA.stats,K=['Learned','Local','Immediate','Longer','Uniform','Persist','Guided 1','Guided 8','Fresh'],F=x=>x.toFixed(4),V=a=>a.map(F).join(' ')
options('seed',DATA.rows.slice(0,12).map(r=>'Piece '+r.seed));options('order',['Motion first','Code first']);options('sample',['Motion return','Motion setback','Code return','Code setback']);options('domain',['Motion','Code']);options('phase',['Returns from step 40','First visit','First return 40–127','Later returns 40–127','Lifetime'])
function draw(){
const e=DATA.rows[12*Number($('order').value)+Number($('seed').value)].samples[$('sample').value],d=$('domain').value,p=$('phase').value
function detail(w,z,f,a,h){return '<details><summary>'+h+' internal predictions</summary>'+table(['Route','8 pairs','32 pairs'],['Local','Guided 1','Guided 8'].map((k,i)=>[k,V(f[0][i]),V(f[1][i])]))+table(['Mixture','Features','Second share','Forecast'],[1,6,7,2,3,0].map((j,i)=>[K[j],V(z[i]),F(w[i]),V(a[j])]))+'</details>'}
$('io').innerHTML='<p>Step '+e.t+' · previous reading '+V(e.x)+'</p>'+table(['Model','Output','Target'],K.map((k,j)=>[k,V(e.out[j]),V(e.target)]))+detail(e.w,e.features,e.fits,e.out,'Continuous')+detail(e.reset[1],e.reset[2],e.reset[3],e.reset[0],'Fresh')+'<details><summary>Retrieved relationships and recent readings</summary>'+e.prior.map((a,i)=>table(['Delay '+[1,8][i],'Matrix'],a.map((v,j)=>[j,V(v)]))).join('')+table(['Time','Reading'],e.history.map((v,i)=>[e.t-e.t%8-32+i,V(v)]))+'</details>'
const max=Math.max(...S.cost[d][p])
$('stats').innerHTML='<p>Mean share assigned to Longer '+F(S.weights[d][p][5])+'</p>'+table(['Model','Error','Saved %','95% interval','Wins /12','Worst','Piece'],K.map((k,j)=>{let [m,l,h,n,w,b]=S.effects[d][p][j],v=S.cost[d][p][j];return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(j?[F(m),F(l)+' to '+F(h),n,F(w),b]:['base','—','—','—','—'])]}))
}
for(const id of ['order','seed','sample','domain','phase'])$(id).onchange=draw
draw()
