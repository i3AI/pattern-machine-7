const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,yn=x=>x?'Yes':'No'
options('item',R.map(x=>x.seed));options('length',[8,16,32]);options('kind',['Connected','Random']);options('step',[1,2,3]);options('tile',Array.from({length:16},(_,i)=>i))
function draw(){
let r=R[+$('item').value],v=r.tests[+$('length').value][+$('kind').value?'uniform':'positive'],i=+$('step').value,j=+$('tile').value,rows=[v.x[i],...v.levels.map(x=>x[i])]
$('demo').innerHTML='<p>Each row uses the same replacement table. The last row leaves two symbols for the final answer.</p><svg width="100%" viewBox="0 0 800 '+(rows.length*43)+'">'+rows.map((row,t)=>row.map((z,k)=>{let w=800/row.length;return '<rect x="'+(w*k+1)+'" y="'+(t*43+1)+'" width="'+(w-2)+'" height="36" rx="4" fill="'+(t%2?'#a7d9cf':'#e6ede9')+'"/><text text-anchor="middle" x="'+(w*(k+.5))+'" y="'+(t*43+25)+'">'+z+'</text>'}).join('')).join('')+'</svg>'+table(['Method','Top → top','Top → bottom','Bottom → top','Bottom → bottom'],[...Object.entries(v.models).map(([k,m])=>[k,...m.pred[i].flat().map(yn)]),['Actual',...v.truth[i].flat().map(yn)]])
$('trace').innerHTML='<p>Tiles 0 and '+j+' can be replaced by tile '+r.models.active.tab[0][j]+'. Each test places one tile on either side.</p>'+table(['Selection','Left tile','Right tile','Entrance','Exit','Reached?','Names left'],['active','random'].flatMap(k=>r.models[k].cases[j].map(([c,v,n])=>{let [l,h,a,b]=r.ctx[c];return [k,l,h,['Top','Bottom'][a],['Top','Bottom'][b],yn(v),n]})))
$('stats').innerHTML=table(['Method','Pair tests this run','Total tests this run'],Object.entries(r.models).map(([k,m])=>[k,m.probes,m.total]).concat([['Pairs',0,1024],['Given',0,0]]))
}
for(let id of ['item','length','kind','step','tile'])$(id).onchange=draw;draw()
