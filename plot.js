'use strict';
const byId = id => document.getElementById(id);
const fmt = n => n.toLocaleString('en-US');
const slider = byId('n');
let source = 'price';
function render() {
  const {R, C, P, N} = moments[source];
  slider.max = N;
  const m = Number(slider.value);
  byId('number').textContent = fmt(m);
  const raw = n => 100 * Math.sqrt((R + (n-1) * P) / n);
  const adjusted = n => 100 * Math.sqrt((R+C) / n);
  const cross = 1 + C / P;
  const diff = adjusted(m) - raw(m);
  byId('verdict').innerHTML = 'RMSE changes from <b>' + raw(m).toFixed(3) + '</b> to <b>' + adjusted(m).toFixed(3) +
      '</b> percentage points. <span class="' + (diff<0?'good':'bad') + '">' +
      (Math.abs(diff)<0.0005 ? 'Nearly equal.' : (diff<0?'Adjustment helps.':'Raw scoring is closer.')) + '</span>';
  byId('note').textContent = 'The adjusted score has lower mean squared error from ' + fmt(Math.floor(cross)+1) + ' questions in this archive. Both axes use a log scale.';
  const X = n => 51 + 424 * Math.log(n/10)/Math.log(N/10);
  const Y = y => 226 - 189 * Math.log(y/.10)/Math.log(55);
  let svg='';
  function line(x,y,x2,y2,c,w=1,d='') {
    svg+='<line x1="'+x+'" y1="'+y+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+d+'"/>';
  }
  function label(x,y,str,anchor='middle') {
    svg+='<text x="'+x+'" y="'+y+'" font-size="13" fill="#455e66" text-anchor="'+anchor+'">'+str+'</text>';
  }
  label(7,19,'RMSE (percentage points)','start');
  for(const tick of [.1,.2,.5,1,2,5]){
    line(51,Y(tick),475,Y(tick),'#d9e3e2');
    label(39,Y(tick)+4,tick,'end');
  }
  for(const tick of [10,30,100,500,N]){
    label(X(tick),248,fmt(tick));
  }
  label(260,275,'Number of questions');
  line(X(m),34,X(m),227,'#71858a',1.2,'3 3');
  for (const [fn,col,dash] of [[adjusted,'#007363',''],[raw,'#af4c1b','7 4']]) {
    const xy = Array.from({length:241},(_,i)=>10*(N/10)**(i/240)).map(n=>X(n)+','+Y(fn(n))).join(' ');
    svg+='<polyline fill="none" points="'+xy+'" stroke="'+col+'" stroke-width="2.8" stroke-dasharray="'+dash+'"/>';
    svg+='<circle cx="'+X(m)+'" cy="'+Y(fn(m))+'" r="4.8" fill="'+col+'" stroke="#fff" stroke-width="1.4"/>';
  }
  byId('plot').innerHTML=svg;
}
for(const b of document.querySelectorAll('[data-source]')){
  b.addEventListener('click',()=>{
    source=b.dataset.source;
    for(const other of document.querySelectorAll('[data-source]')) other.setAttribute('aria-pressed', String(b===other));
    render();
  });
}
slider.addEventListener('input',render);
render();
