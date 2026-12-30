const get=id=>document.getElementById(id);
function draw(){
 const d=+get('distance').value,end=+get('finish').value,hide=get('view').selectedIndex===1;
 let html='<rect width="470" height="265" fill="#122e38" rx="7"/>';
 for(let j=0;j<2;j++){
  const center=(end-(j?0:d)+13)%13;
  const y=35+j*130;
  html+='<text x="20" y="'+(y-10)+'" font-size="16" fill="white">'+(j?'After':'Before')+(hide&&!j?' · hidden':' · center at '+center)+'</text>';
  for(let i=0;i<13;i++)for(let k=0;k<5;k++){
   const u=(i-center+15)%13;
   const color=(hide&&!j)||u>4?'#284751':['#f9a878','#b8512d','#f37d42','#f6d7b5','#d86939'][(u*u+k*3+u*k)%5];
   html+='<rect x="'+(21+33*i)+'" y="'+(y+k*18)+'" width="31" height="16" fill="'+color+'"/>';
  }
 }
 get('frames').innerHTML=html;
 get('caption').textContent=hide?'All four distances give exactly this final picture. A double push from mark 8 could end at 10, 12, 14 or 16.':'A double push to the right from mark 8 would end at '+(8+2*d)+'. The two pictures reveal a movement of '+d+' space'+(d>1?'s.':'.');
}
const labels={fixed_pair:'Fixed start · both pictures',fixed_last:'Fixed start · last picture',random_last:'Random start · last picture',random_pair:'Random start · both pictures',random_align:'Random start · alignment scores'};
function plot(){
 const s=get('seed').value,g=get('group').value;
 get('bars').innerHTML=Object.entries(labels).map(([mode,label])=>{
  const runs=DATA.rows.filter(r=>r.mode===mode&&(s==='all'||r.seed===+s));
  const v=runs.reduce((sum,r)=>sum+(g==='all'?r.accuracy:r.per_gain[g-1]),0)*100/runs.length;
  return '<div style="margin:18px 0"><div class="row"><span>'+label+'</span><b>'+v.toFixed(2)+'%</b></div><div style="height:12px;background:#e7eeea"><div style="height:100%;background:'+(mode.endsWith('last')?'#b84425':'#006e6a')+';width:'+v+'%"></div></div></div>';
 }).join('');
}
for(const id of ['distance','view','finish'])get(id).oninput=draw;
for(const id of ['seed','group'])get(id).onchange=plot;
draw();plot();
