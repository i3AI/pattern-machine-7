const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,K=Object.keys(rows[0].models),f=x=>Math.abs(x)<1e-8?'0':x.toFixed(5)
options('world',rows.map(r=>r.world));options('model',K);$('model').value=String(K.indexOf('repeat'))
function draw(){
let r=rows[+$('world').value],c=r.cases[+$('ref').value],n=r.n,t=+$('state').value,k=K[+$('model').value],p=c.partner[t],m=c.models[k].match
$('demo').innerHTML='<p>Light at old '+(c.s.indexOf(c.ref)+1)+' and new '+(c.t.indexOf(c.ref)+1)+' · Actual old name '+(1+p)+' · Its final reward '+f(c.reward[p])+'</p><svg width="100%" viewBox="0 0 704 '+(42*Math.ceil(n/16))+'">'+c.s.map((_,i)=>'<g transform="translate('+(44*(i%16)+3)+' '+(42*Math.floor(i/16)+3)+')"><rect height="34" width="36" fill="'+(m[i]===m[n+t]?'#67ceb1':'#e6eded')+'" stroke="'+(i===p?'#de8e10':'none')+'" stroke-width="4"/><text x="18" y="23" text-anchor="middle">'+(1+i)+'</text></g>').join('')+'</svg>'+table(['Method','Matches','Predicted A / B','Pick','Actual A / B'],K.map(j=>{let e=c.models[j],v=e.q[t];return [j,e.match.slice(0,n).filter(z=>z===e.match[n+t]).length,v.map(f).join(' / '),v[0]>=v[1]?'A':'B',e.actual[t].map(f).join(' / ')]}))
$('stats').innerHTML=table(['Method','Groups','Unique','Lost reward'],K.map(j=>{let a=r.models[j];return [j,a.groups.toFixed(2),(100*a.unique).toFixed(2)+'%',f(a.regret)]}))
}
function resetWorld(){let a=Array.from({length:rows[+$('world').value].n},(_,i)=>i+1);options('ref',a);options('state',a);draw()}
$('world').onchange=resetWorld;for(let id of ['ref','state','model'])$(id).onchange=draw;resetWorld()
