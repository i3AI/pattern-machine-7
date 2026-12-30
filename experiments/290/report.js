const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ring','stock','register','dial'],K=Object.keys(R[0].ring.models),fmt=a=>a.map(v=>v.toFixed(3)).join(' · ')
options('world',W);options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6]);$('world').value='2';$('item').value='5';$('sample').value='3'
function draw(){
 const w=W[$('world').value],r=R[$('item').value][w],i=$('sample').value,a=r.actions[i],z=r.views[i],b=a[3]
 $('demo').innerHTML='<p>Reading '+z[0]+' → button '+a[0]+' → reading '+z[1]+' → button '+a[1]+' → reading '+z[2]+'. Required second button '+b+'. Payoffs for readings 0 through 3 · '+fmt(r.pay[i])+'</p>'+table(['First forecast','Next button 0','Next button 1'],['previous','first'].map((k,j)=>[j?'Current':'Previous',...r[k][i].map(fmt)]))+'<p>Recorded exploration used '+a[2]+' then '+b+'. Readings were '+r.next[i]+' then '+r.observed[i]+'. Bars below show expected payoff for each first button.</p>'
 const bars=v=>v.map(x=>'<div style="background:#a9dcca;width:'+Math.round(140*x)+'px;min-width:44px;margin:3px;padding:2px">'+x.toFixed(3)+'</div>').join('')
 $('pairs').innerHTML=table(['Method','Final probabilities starting with 0','Starting with 1','Payoffs 0 / 1','Choice'],[...K,'physical'].map(k=>{let m=r.models[k],q=m?m.pred[i]:r.truth[i],v=m?m.values[i]:r.value[i];return [k,fmt(q[0][b]),fmt(q[1][b]),bars(v),v[1]>v[0]?1:0]}))
 $('stats').innerHTML=table(['Method','Regret','Forecast error','Coefficients'],K.map(k=>[k,...['regret','loss'].map(j=>(R.reduce((s,t)=>s+t[w].models[k][j],0)/R.length).toFixed(5)),r.models[k].size]))
}
for(const id of ['item','world','sample'])$(id).onchange=draw
draw()
