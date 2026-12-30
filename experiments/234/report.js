const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,W=['ring','stock','register','dial'],K=Object.keys(rows[0].ring.shift.models),f=x=>Math.abs(x)<1e-8?'0':x.toFixed(5)
options('policy',['Different','Equal']);options('world',W);$('world').value='2';options('item',rows.map(r=>r.seed));options('model',K);$('model').value=String(K.indexOf('standardBack'))
function draw(){
let policy=+$('policy').value?'matched':'shift',w=W[+$('world').value],c=rows[+$('item').value][w][policy],n=c.n,t=+$('state').value,k=K[+$('model').value],p=c.partner[t],m=c.models[k].match[t],tr=a=>a.slice(0,3).map(([i,b,j])=>(i+1)+' '+('AB'[b])+' → '+(j+1)).join(' · ')
$('demo').innerHTML='<p>Old practice · '+tr(c.source)+'<br>New practice · '+tr(c.target)+'</p><p>Light at old '+(c.s.indexOf(c.ref)+1)+' and new '+(c.t.indexOf(c.ref)+1)+' · Actual old name '+(1+p)+' · Its final reward '+f(c.reward[p])+'</p><svg width="100%" viewBox="0 0 704 '+(42*Math.ceil(n/16))+'">'+c.s.map((_,i)=>'<g transform="translate('+(44*(i%16)+3)+' '+(42*Math.floor(i/16)+3)+')"><rect height="34" width="36" fill="'+(m.includes(i)?'#67ceb1':'#e6eded')+'" stroke="'+(i===p?'#de8e10':'none')+'" stroke-width="4"/><text x="18" y="23" text-anchor="middle">'+(1+i)+'</text></g>').join('')+'</svg>'+table(['Method','Matches','Predicted A / B','Pick','Actual A / B'],K.map(j=>{let e=c.models[j],v=e.q[t];return [j,e.match[t].length,v.map(f).join(' / '),v[0]>=v[1]?'A':'B',e.actual[t].map(f).join(' / ')]}))
$('stats').innerHTML=table(['Method','Unique','Lost','Empty','Regret'],K.map(j=>[j,...['unique','lost','missing','regret'].map(a=>f(rows.reduce((s,r)=>s+r[w][policy].models[j][a],0)/rows.length))]))
}
function resetWorld(){options('state',Array.from({length:rows[0][W[+$('world').value]].shift.n},(_,i)=>i+1));draw()}
$('world').onchange=resetWorld;for(let id of ['state','item','model','policy'])$(id).onchange=draw;resetWorld()
