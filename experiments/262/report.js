const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,f=x=>x.toFixed(6)
options('item',R.map(x=>x.seed));options('source',['Learned','Exact']);options('state',[0,1]);options('action',['A','B']);options('light',['Off','On'])
function draw(){
let w=['learned','exact'][+$('source').value],r=R[+$('item').value][w],d=r.demo,i=+$('state').value,a=+$('action').value,l=+$('light').value,M=Object.entries(r.models),p=d.target[i][a][l],v=m=>m.values[i][a][l],avg=(k,fn)=>R.reduce((s,x)=>s+fn(x[w].models[k]),0)/R.length
$('demo').innerHTML='<p>Chance of seeing this reading '+f(d.reading[i][a][l])+'. True chance of the first set '+f(p)+'.</p><svg width="100%" viewBox="0 0 610 300">'+M.map(([k,m],j)=>'<text x="3" y="'+(j*32+22)+'">'+k+'</text><rect x="138" y="'+(j*32+4)+'" height="23" width="'+(365*v(m))+'" fill="#55b999"/><text x="514" y="'+(j*32+22)+'">'+f(v(m))+'</text>').join('')+'<path d="M'+(138+365*p)+' 0v290" stroke="#b84425" stroke-width="3"/></svg>'+table(['Method','Choice','Actual success'],M.map(([k,m])=>[k,v(m)>=.5?'First':'Second',f(v(m)>=.5?p:1-p)]))+'<details><summary>Light rule, set membership and full forecasts</summary>'+table(['Name','Light','First set','Truth',...M.map(x=>x[0])],d.goal.map((x,j)=>[j,d.lamp[j],x,f(d.truth[i][a][l][j]),...M.map(([k,m])=>f(m.prob[i][a][l][j]))]))+'</details>'
$('stats').innerHTML=table(['Method','Error','Lost success','Mean groups per step','Entries'],M.map(([k,m])=>[k,f(avg(k,x=>x.error)),f(avg(k,x=>x.regret)),m.sizes.map((_,j)=>avg(k,x=>x.sizes[j]).toFixed(1)).join(' → '),m.stored?Math.round(avg(k,x=>x.stored)):'—']))
}
for(let id of ['item','source','state','action','light'])$(id).onchange=draw;draw()
