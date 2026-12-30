;(()=>{
 const node=id=>document.getElementById(id);
 const n=node('examples').dataset.exp, pct=x=>(100*x).toFixed(2)+'%';
 const table=(headers,rows)=>'<div class="scroll"><table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(d=>'<td>'+d+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
 const labels={continuous:'Two decimal numbers',two:'Two bits',three:'Three bits',fixed_pair:'Fixed · both pictures',fixed_last:'Fixed · last only',random_pair:'Random · both pictures',random_last:'Random · last only',random_align:'Random · alignment scores',raw:'Original',blank:'Remove lone picture',shift:'Give movement',both:'Both changes',single:'Individual outcomes',pooled:'Past frequencies',global:'All carts',cue:'Matching carts'};
 node('exRun').innerHTML=[...new Set(DATA.rows.map(x=>x.seed))].map(x=>'<option>'+x+'</option>').join('');
 function frame(x,title){
   return '<figure><svg role="img" aria-label="'+title+'" viewBox="0 0 260 100">'+x.map((v,j)=>'<rect x="'+j%13*20+'" y="'+Math.floor(j/13)*20+'" width="20" height="20" stroke="#122e38" fill="'+(v?'rgb('+[255,164,110].map(c=>Math.round(c*v)).join(',')+')':'#264954')+'"/>').join('')+'</svg><figcaption>'+title+'</figcaption></figure>';
 }
 function render(){
   const s=+node('exRun').value,caseNo=node('exCase').value;
   const rows=DATA.rows.map((r,i)=>({...r,example:DATA.examples[i]})).filter(r=>r.seed===s);
   if(n==='008'){
     const r=rows.find(r=>r.reliability===+node('exLevel').value);
     const q=node('exQuery').selectedIndex;
     const f=r.example.find(e=>e.pattern===caseNo&&e.query===q);
     const labels=['Correct distribution','Choose one light','Add clues','Count pairs','Neural network'];
     node('exOutput').innerHTML='<p>Lights from left to right: '+[...caseNo].map((x,i)=>'<b style="color:'+(x==='1'?'#006e6a':'#994125')+'">'+(x==='1'?'ON':'OFF')+'</b>').join(' · ')+'. Cart A uses light '+(r.assignment[0]+1)+' and B uses light '+(r.assignment[1]+1)+'. The displayed name is '+(q?'B':'A')+'.</p>'+table(['Forecast','1 space','2 spaces','3 spaces','4 spaces'],[f.truth,...f.p].map((a,i)=>[labels[i],...a.map(pct)]))+'<small>Final forecasts after 4,096 training examples. The first row gives the correct probabilities for the selected display.</small>';
     return;
   }
   const kind=node('exMissing')?.value||'visible';
   const inputs=rows.map(r=>r.example[kind][+caseNo]);
   const {idx,x,q}=inputs[0],g=Math.floor(idx/8)+1, cmd=[-2,-1,1,2][q.indexOf(1)], target=8+cmd*g;
   const data=inputs.map(({x,q,z,p},i)=>{
     const row=rows[i], code=row.mode==='continuous'||n==='002'?z.map(v=>v.toFixed(3)).join(', '):z.map(v=>+(v>0)).join('');
     const name=n==='004'?labels[row.mode]+' · '+labels[row.condition]:labels[row.condition||row.mode];
     const best=Math.max(...p);
     let obs=kind==='masked'?'Last picture only':'Both pictures';
     if(row.mode.endsWith('last'))obs='Last picture only';
     if(row.mode==='random_align')obs='13 alignment scores';
     if(n==='004'&&kind==='masked'&&['blank','both'].includes(row.condition))obs='No pictures';
     if(n==='004'&&kind==='visible'&&['shift','both'].includes(row.condition))obs='Movement '+(4*x[0]);
     return {name,obs,code,best:p.indexOf(best),p};
   });
   const ideal=Array(17).fill(0);
   if(kind==='visible')ideal[target]=1;
   else for(let i=1;i<=4;i++)if(n!=='006'||(i>2)===(g>2))ideal[8+cmd*i]=n==='006'?.5:.25;
   const extra=n==='006'&&kind==='masked'?' Indicator: '+(g<=2?'short':'long')+'.':'';
   const sign=v=>v>0?'+'+v:String(v);
   node('exOutput').innerHTML='<div class="exframes">'+frame(x.slice(0,65),kind==='masked'?'First picture withheld':'Before the first push')+frame(x.slice(65,130),'After the first push')+'</div>'+
    '<p>First push '+sign(x[130])+'. Second push '+sign(cmd)+' from position 8.'+extra+' Observed answer: <b>position '+target+'</b>. '+(kind==='masked'?'Several answers fit the available evidence. Compare the full probabilities below.':'The cart moved '+g+' space'+(g>1?'s':'')+' on the first push.')+'</p>'+
    (n==='002'?'<small>This example uses camera offset zero for the random-start models, so all versions have the same source pictures. Their training distributions differ.</small>':'')+
    table(['Model','Input used','Message','Top position','Confidence','Probability on observed answer'],data.map(d=>[d.name,d.obs,d.code,d.best,pct(d.p[d.best]),pct(d.p[target])]))+
    '<details><summary>All 17 output probabilities and exact inputs</summary>'+
    table(['Position','Ideal',...data.map(d=>d.name)],ideal.map((v,j)=>[j,pct(v),...data.map(d=>pct(d.p[j]))]))+
    '<p>Numbers below are the exact encoder inputs in row order. The first 130 slots hold pixel values or their replacements. The remaining entries are the first command and any extra signal. The decoder also receives four indicators for commands −2, −1, +1, +2, in that order.</p>'+
    inputs.map((d,i)=>'<details><summary>'+data[i].name+'</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+JSON.stringify({encoder:d.x,secondCommand:d.q,message:d.z,probabilities:d.p},null,1)+'</pre></details>').join('')+'</details>';
 }
 for(const id of ['exRun','exLevel','exCase','exQuery','exMissing'])if(node(id))node(id).onchange=render;
 render();
})();
