const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,yn=x=>x?'Yes':'No',path=x=>x.join('')||'Empty'
options('item',R.map(x=>x.seed));options('symbol',Array.from({length:16},(_,i)=>i));$('symbol').value='12';options('set',[1,2,3,4,5,6,7,8,'32 random','32 connected']);$('set').value='8'
function draw(){
let r=R[+$('item').value],id=+$('symbol').value,g=r.bank.both,t=r.tests[+$('set').value],i=+$('path').value,x=t.x[i],z=x.map(v=>g.prim[v]),levels=[z]
while(z.length>1){let q=[];for(let j=0;j<z.length;j+=2)q.push(j+1<z.length?g.tab[z[j]][z[j+1]]:z[j]);z=q;levels.push(z)}
$('trace').innerHTML='<p>Representative path · '+path(g.reps[id])+'. Each square is a measured response. Green means the signal arrives. Rows give left additions and columns give right additions, in order empty, 0, 1, 2.</p><svg width="100%" viewBox="0 0 580 188">'+g.sigs[id].map((v,j)=>'<rect x="'+(14+44*(j%4))+'" y="'+(5+44*Math.floor(j/4))+'" width="40" height="40" rx="4" fill="'+(v?'#62c2a7':'#dee6e6')+'"/><text x="'+(20+44*(j%4))+'" y="'+(30+44*Math.floor(j/4))+'">'+yn(v)+'</text>').join('')+'<text x="239" y="32">Hidden effect for verification</text>'+[0,1,2,3].map(k=>(g.values[id]&(1<<k))?'<path d="M280 '+(70+78*Math.floor(k/2))+'L510 '+(70+78*(k%2))+'" stroke="#277d75" stroke-width="4"/>':'').join('')+[280,510].flatMap(a=>[70,148].map(b=>'<circle cx="'+a+'" cy="'+b+'" r="7" fill="#193840"/>')).join('')+'</svg>'
$('demo').innerHTML='<p>Input tiles · '+path(x)+'. True arrival · '+yn(t.truth[i])+'</p>'+table(['Round','Both symbols'],levels.map((l,j)=>[j,l.join(' · ')]))+table(['Method','Predicted arrival','Errors in this set'],Object.entries(t.examples).map(([k,v])=>[k,yn(v[i]),t.errors[k]+' / '+t.n]))
$('stats').innerHTML=table(['Method','Inventory by round','Test requests','Distinct paths tested'],Object.entries(r.bank).map(([k,v])=>[k,v.sizes.join(' → '),v.requests,v.probes]))
}
function resetPath(){let t=R[+$('item').value].tests[+$('set').value];options('path',t.x.map((_,j)=>j+1));draw()}
$('item').onchange=$('set').onchange=resetPath;$('path').onchange=$('symbol').onchange=draw;resetPath()
