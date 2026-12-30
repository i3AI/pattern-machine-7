const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const keys=Object.keys(DATA.rows[0].models),f=x=>x.toFixed(4),name=k=>'L'+(1+(k>>1))+' × D'+(1+k%2)
options('seed',DATA.rows.map(r=>r.seed));const labels=['First early','First late','New early','New late','Return early','Return late'];options('item',labels);$('item').value='4'
function draw(){
let r=DATA.rows[$('seed').value],i=+$('item').value,s=r.models.scheduled.route[i],e=[0,1,2,3].map(k=>s<0||k===s?1:0)
$('demo').innerHTML='<svg width="100%" viewBox="0 0 620 170">'+e.map((v,k)=>{let y=30+110*(k>>1),z=30+110*(k%2);return '<path d="M100 '+y+'L520 '+z+'" stroke="'+(s===k?'#00776f':'#ccc')+'" stroke-width="'+(s===k?5:2)+'"/><text x="180" y="'+(y*.77+z*.23-5)+'">'+v?'active':'paused'+'</text>'}).join('')+[0,1].map(j=>'<text x="5" y="'+(35+110*j)+'">L'+(j+1)+' · '+r.symbols[i][j]+'</text><text x="530" y="'+(35+110*j)+'">D'+(j+1)+' · '+r.aux[i][j]+'</text>').join('')+'</svg><p>Tick '+(r.events[i]+1)+' · Selected '+(s<0?'all':name(s))+' · true '+name(r.target[i])+' · observed '+r.observed[i]+' after '+(r.buttons[i]?'B':'A')+'</p>'+table(['Lower unit','Emitted','A','B'],r.low[i].map((q,j)=>['L'+(j+1),r.emitted[i][j]?'Yes':'No',...q.map(f)]))+table(['Method','A','B','Choice'],[...keys,'true'].map(k=>{let q=k==='true'?(r.preferred[i]?[.1,.9]:[.9,.1]):r.models[k].q[i];return [k,...q.map(f),q[1]>q[0]?'B':'A']}))
}
function plot(id,x){$(id).innerHTML=table(['Method',...labels],keys.map(k=>[k,...labels.map((_,i)=>f(DATA.rows.reduce((s,r)=>s+r.models[k].windows[i][x],0)/20))]))}
plot('stats','success');plot('loss','loss')
$('seed').onchange=draw;$('item').onchange=draw;draw()
$('cost').innerHTML=table(['Method','Upper updates','Log loss'],keys.map(k=>[k,...['updates','loss'].map(x=>f(DATA.rows.reduce((s,r)=>s+r.models[k][x],0)/20))]))
