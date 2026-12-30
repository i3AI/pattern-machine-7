const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ring','stock','register','dial'],K=Object.keys(R[0].ring.models),fmt=a=>a.map(x=>x.toFixed(3)).join(' · ')
options('world',W);options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6,7,8]);$('world').value='2'
function draw(){
 const w=W[$('world').value],r=R[$('item').value][w],i=Number($('sample').value),b=r.blocks[i]
 $('demo').innerHTML='<svg viewBox="0 0 432 150" style="width:100%;max-width:600px" role="img" aria-label="Weight on Forecast">'+r.blocks.map((q,j)=>'<rect x="'+(54*j+3)+'" y="'+(114-94*q.weight)+'" height="'+94*q.weight+'" width="44" fill="'+(i===j?'#b25b26':'#16756a')+'"/><text x="'+(54*j+5)+'" y="'+(108-94*q.weight)+'" font-size="12">'+(q.weight*100).toFixed(1)+'%</text><text x="'+(54*j+19)+'" y="134">'+(j+1)+'</text>').join('')+'</svg><p>Weight on Forecast by block. Orange marks this example. Blend put '+(b.shortWeight*100).toFixed(1)+'% on Short.</p><p>Views '+b.views.join(', ')+' with buttons '+b.actions.slice(0,2).join(', ')+'. Required second button '+b.actions[3]+'. Payoffs '+fmt(b.pay)+'. The random walk tried '+b.actions[2]+' first, saw '+b.next+' then '+b.observed+'.</p>'+table(['First unit','Next button 0','Next button 1'],['previous','first'].map((k,j)=>[j?'Current':'Previous',...b[k].map(fmt)]))
 $('pairs').innerHTML=table(['Model','Final readings starting with 0','Starting with 1','Choice'],K.map(k=>[k,...b.models[k].pred.map(fmt),b.models[k].choice]))
 $('stats').innerHTML=table(['Model','Forecast error','Regret'],K.map(k=>[k,...['loss','regret'].map(a=>(R.reduce((s,r)=>s+r[w].models[k][a],0)/R.length).toFixed(6))]))
}
for(const id of ['item','sample','world'])$(id).onchange=draw
draw()
