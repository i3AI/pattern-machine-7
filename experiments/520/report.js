const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const S=DATA.stats,K=['Bank','Wrong','Pool','Scale','Erase','Local'],F=x=>x.toFixed(4),V=a=>a.map(F).join(' ')
options('seed',DATA.rows.slice(0,12).map(r=>'Piece '+r.seed));options('order',['Motion first','Code first']);options('sample',['Motion return','Motion setback','Code return','Code setback']);options('domain',['Motion','Code']);options('phase',['Returns from step 40','Early 40–127','Later 128–1023'])
function draw(){
const e=DATA.rows[12*Number($('order').value)+Number($('seed').value)].samples[$('sample').value],d=$('domain').value,p=$('phase').value
$('io').innerHTML='<p>Step '+e.t+' · previous reading '+V(e.x)+'</p><p>Bank took slot '+e.ids[0]+'. Wrong took slot '+e.ids[1]+'. Occupied slots '+e.ids[2]+'.</p>'+table(['Model','Output','Target'],K.map((k,j)=>[k,V(e.out[j]),V(e.target)]))+'<details><summary>Fits, mixtures and retrieved matrices</summary>'+table(['Input prior','8 pairs','32 pairs'],K.map((k,j)=>[k,...[0,1].map(i=>V(j===5?e.local[i]:e.fits[i][j]))]))+table(['Mixture','Features','Second fraction','Output'],['Local windows','Bank windows','Local toward Bank'].map((k,j)=>[k,V(e.features[j]),F(e.w[j]),V(j===1?e.fits[0][0].map((a,i)=>a+e.w[1]*(e.fits[1][0][i]-a)):e.out[j===0?5:0])]))+e.prior.map((a,i)=>table([K[i],'Matrix'],a.map((v,j)=>[j,V(v)]))).join('')+table(['Time','Observation'],e.history.map((v,i)=>[e.t-e.t%8-33+i,V(v)]))+'</details>'
const max=Math.max(...S.cost[d][p])
$('stats').innerHTML=table(['Model','Error','Saved %','95% interval','Wins /12','Worst','Piece'],K.map((k,j)=>{let [m,l,h,n,w,b]=S.effects[d][p][j],v=S.cost[d][p][j];return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(j?[F(m),F(l)+' to '+F(h),n,F(w),b]:['base','—','—','—','—'])]}))
}
for(const id of ['order','seed','sample','domain','phase'])$(id).onchange=draw
draw()
