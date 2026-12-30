const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const S=DATA.stats,K=['Shared','Fresh','Fast','Slow','Half','Recent','Saved','Reset'],F=x=>x.toFixed(3),V=x=>x.map(F).join(' ')
options('order',['Motion → code → motion','Code → motion → code']);options('seed',Array.from({length:12},(_,i)=>'Piece '+i));options('sample',['First visit','Middle visit','First step back','Return','Largest setback']);options('phase',['First visit','First 128 after switch','Middle visit','First step back','First 128 back','Full return']);$('phase').value='1'
function draw(){
const o=+$('order').value,e=DATA.rows[o*12+(+$('seed').value)].examples[$('sample').value],p=$('phase').value
$('io').innerHTML=table(['Predictor','Input','Output','Target'],['Fast','Slow','Reset fast','Reset slow'].map((k,j)=>[k,j>=2&&e.t==3072?'New start':V(j%2?e.block:e.prev),V(e.extra[j]),V(j%2?e.mean:e.target)]))+table(['Model at '+e.t,'Receiver features','Slow fraction','Prediction','Actual'],K.map((k,j)=>[k,[0,1,6,7].includes(j)?V(e.extra[[4,5,0,0,0,0,5,6][j]]):j==5?F(e.extra[4][2]):'Fixed',F(e.w[j]),V(e.out[j]),V(e.target)]))
const max=Math.max(...S.cost[o][p])
$('stats').innerHTML=table(['Model','Error','Shared saved %','95% interval','Wins /12','Worst %','Piece'],K.map((k,j)=>{let [m,l,h,n,w,b]=S.effects[o][p][j],v=S.cost[o][p][j];return [k,'<meter max="'+max+'" value="'+v+'"></meter> '+F(v),...(j?[F(m),F(l)+' to '+F(h),n,F(w),b]:['base','—','—','—','—'])]}))
}
for(const id of ['order','seed','sample','phase'])$(id).onchange=draw
draw()
