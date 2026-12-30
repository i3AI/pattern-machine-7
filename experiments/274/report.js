const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,f=x=>(x*100).toFixed(2)+'%',yn=x=>x?'Yes':'No'
options('item',R.map(x=>x.seed));options('kind',['With a connection','Random']);options('step',[1,2,3,4,5,6,7,8]);options('input',['Top','Bottom']);options('exit',['Top','Bottom'])
function draw(){
let r=R[+$('item').value],w=+$('kind').value?'uniform':'positive',v=r[w],i=+$('step').value,a=+$('input').value,b=+$('exit').value,x=v.x[i],active=[a===0,a===1],svg=''
x.forEach((z,j)=>{let left=24+88*j,code=r.s[z],next=[false,false];svg+='<rect x="'+left+'" y="28" width="72" height="100" rx="5" fill="#e6efed"/><text x="'+(left+26)+'" y="19">'+z+'</text>';for(let l=0;l<2;l++){let y=50+56*l;svg+='<path d="M'+(left-16)+' '+y+'h16" stroke="'+(active[l]?'#08745f':'#bac6c6')+'" stroke-width="4"/>';for(let m=0;m<2;m++)if(code&(1<<(l*2+m))){next[m]=next[m]||active[l];svg+='<path d="M'+left+' '+y+'L'+(left+72)+' '+(50+56*m)+'" stroke="'+(active[l]?'#08745f':'#bac6c6')+'" stroke-width="4"/>'}}active=next})
let z=x,groups=[];for(let u of r.matched.levels){z=Array.from({length:z.length/2},(_,j)=>u.map[z[2*j]][z[2*j+1]]);groups.push(z.join(' · '))}
$('demo').innerHTML='<svg width="100%" viewBox="0 0 740 140">'+svg+'<circle cx="719" cy="'+(50+56*b)+'" r="7" fill="'+(active[b]?'#08745f':'#bd4b24')+'"/></svg><p>Pair messages · '+groups[0]+'　 Four-tile messages · '+groups[1]+'. Actual connection · '+yn(v.target[i][a][b])+'</p>'+table(['Method','Four port answers by row','Selected answer'],Object.entries(v.models).map(([k,m])=>[k,m.pred[i].map(t=>t.map(yn).join(', ')).join(' / '),yn(m.pred[i][a][b])]))
$('stats').innerHTML=table(['Method','Error','False positives','False negatives'],Object.keys(v.models).map(k=>[k,...['error','fp','fn'].map(t=>f(R.reduce((s,u)=>s+u[w].models[k][t],0)/R.length))]))
}
for(let id of ['item','kind','step','input','exit'])$(id).onchange=draw;draw()
