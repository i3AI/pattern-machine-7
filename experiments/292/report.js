const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ring','stock','register','dial'],L=[512,4096],K=Object.keys(R[0].ring[512].models),fmt=a=>a.map(x=>x.toFixed(3)).join(' · ')
options('world',W);options('length',L);options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6])
function draw(){
 const w=W[$('world').value],l=L[$('length').value],r=R[$('item').value][w],i=$('sample').value,M=r[l].models,t=r.train,a=t.actions[i],v=t.views[i],b=r.actions[i][3]
 $('demo').innerHTML='<p>Training · views '+v.slice(0,3).join(', ')+' with buttons '+a.slice(0,2).join(', ')+'. Button '+a[2]+' gave '+v[3]+', then button '+a[3]+' gave '+v[4]+'. Entries run from reading 0 through 3.</p>'+table(['Training target','Second button 0','Second button 1'],K.map(k=>[k,...[0,1].map(j=>k==='observed'?(j===a[3]?fmt(M[k].target[i]):'unused'):fmt(M[k].target[i][j]))]))
 $('pairs').innerHTML='<p>Test · views '+r.views[i].join(', ')+' with buttons '+r.actions[i].slice(0,2).join(', ')+'. Payoffs '+fmt(r.pay[i])+'. Required second button '+b+'. Exploration tried '+r.actions[i][2]+' first, saw '+r.next[i]+' and finished at '+r.observed[i]+'.</p>'+table(['First unit','Next button 0','Next button 1'],['previous','first'].map((k,j)=>[j?'Current':'Previous',...r[k][i].map(fmt)]))+table(['Forecast','Starting with 0','Starting with 1','Choice'],[...K,'physical'].map(k=>{let m=M[k],q=m?m.pred[i]:r.truth[i];return [k,fmt(q[0][b]),fmt(q[1][b]),m?m.choice[i]:Number(r.value[i][1]>r.value[i][0])]}))
 $('stats').innerHTML=table(['Method','512 error','512 regret','4,096 error','4,096 regret'],K.map(k=>[k,...L.flatMap(n=>['loss','regret'].map(a=>(R.reduce((s,t)=>s+t[w][n].models[k][a],0)/R.length).toFixed(5)))]))
}
for(const id of ['item','length','sample','world'])$(id).onchange=draw
draw()
