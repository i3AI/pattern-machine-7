const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['motion','sound','diffusion'],N=['Lower','Blend','Last','Separate','Pooled'],K=['Behavior','Slot','Hold','Shift','Flat','Last','Separate'],F=x=>x.toFixed(4)
options('world',W);options('item',R.map(r=>r.seed));options('visit',[1,2,3,'Return']);options('sample',['Early · ticks 5–8','Late · ticks 513–516']);options('site',[1,2,3,4,5,6,7,8]);options('window',['Decision','Early','Late'])
function draw(){
 const d=+$('world').value,A=R.map(r=>r[W[d]]),v=+$('visit').value,a=A[+$('item').value],e=a.examples[2*v+(+$('sample').value)],j=+$('site').value,vis=[0,1,2,0].map((k,i)=>(i+1)+' · '+W[(d+k)%3])
 $('demo').textContent=vis[v]+'. The learner ended this visit with '+a.counts[v][0]+' occupied slots and performed '+a.counts[v][1]+' merges during it. Green means positive, orange negative. Darker colors indicate larger magnitudes.'
 const cells=x=>x.map(y=>'<span style="padding:3px;background:rgba('+(y<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(y))*.65+')">'+y.toFixed(2)+'</span>')
 $('grid').innerHTML=table(['Channel',1,2,3,4,5,6,7,8],[['Previous tick',...cells(e.prev)],['Current input',...cells(e.x)],...e.path.map((x,t)=>['Behavior +'+(t+1),...cells(x)]),['Actual +4',...cells(e.target[3])]])
 $('pairs').innerHTML=[N,K].map((keys,i)=>table([i?'Four ticks ahead':'One tick ahead','Forecast','Actual'],keys.map((k,t)=>[k,F((i?e.far:e.near)[t][j]),F(e.target[i?3:0][j])]))).join('')
 $('steps').innerHTML=table(['Tick','Lower','Behavior','Upper weight','Blend','Actual'],e.path.map((x,t)=>[t+1,F(e.short[0][t][j]),F(x[j]),(100*e.w[t]).toFixed(1)+'%',F(e.short[1][t][j]),F(e.target[t][j])]))
 const w=['','early','late'][+$('window').value]
 $('stats').innerHTML=[N,K].map((keys,i)=>table([i?'Four ticks':'One tick',...vis],keys.map((k,t)=>[k,...vis.map((_,b)=>(A.reduce((s,r)=>s+r.visits[b][w||(b===3?'early':'late')][i?'far':'near'][t],0)/A.length).toFixed(5))]))).join('')
}
for(const id of ['world','item','visit','sample','site','window'])$(id).onchange=draw
draw()
