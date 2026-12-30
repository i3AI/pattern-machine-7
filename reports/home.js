const canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d');
const range=document.querySelector('#scale');
function draw(){
  const k=+range.value/100;
  ctx.setTransform(2,0,0,2,0,0);
  ctx.clearRect(0,0,540,317);
  const point=(i,j)=>{
    const x=i/110,y=j/42;
    const disp=48*Math.sin(6.28*x+3*y)+20*Math.cos(11*y-5*x)
        +(1-k)*(19*Math.sin(34*x+19*y)+11*Math.cos(63*x-24*y)+6*Math.sin(140*x+48*y));
    return [30+x*383+y*102,121+116*y+disp-42*x];
  };
  for(let j=0;j<=42;j++){
    ctx.beginPath();
    for(let i=0;i<=110;i++)ctx.lineTo(...point(i,j));
    ctx.strokeStyle=j%10===0?'#ff9169':'rgba(139,228,213,'+(.42+.48*j/42)+')';
    ctx.lineWidth=j%10===0?1.9:.82;ctx.stroke();
    if(j%5===0)for(let i=4;i<=110;i+=11){
      ctx.beginPath();ctx.arc(...point(i,j),j%10?1.6:2.6,0,7);ctx.fillStyle=j%10?'#a6eee3':'#ffab85';ctx.fill();
    }
  }
}
range.addEventListener('input',draw);draw();
const toc=[...document.querySelectorAll('.toc a')];
function highlight(){
  const here=toc.filter(a=>document.querySelector(a.hash).getBoundingClientRect().top<120).pop();
  toc.forEach(a=>a.classList.toggle('active',a===here));
}
addEventListener('scroll',highlight,{passive:true});highlight();
