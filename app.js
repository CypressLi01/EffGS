const scenes = [['Building',720],['Rubble',720],['Garden',622],['Room',640]];
const crops = [
  ['building-0','Building','000097'],['building-1','Building','001649'],
  ['rubble-0','Rubble','001328'],['rubble-1','Rubble','001577'],
  ['flowers-featured','Flowers','_DSC9048'],['garden-featured','Garden','DSC08012'],
  ['garden-0','Garden','DSC07964'],['garden-1','Garden','DSC07988'],
  ['flowers-0','Flowers','_DSC9088'],['flowers-1','Flowers','_DSC9208'],
  ['room-0','Room','DSCF4899'],['room-1','Room','DSCF4851']
];
const $ = s => document.querySelector(s);
const video = $('#movie'), screenBox = $('#screen'), seek = $('#scrub');
let current = 0, speed = 1, resumeWhenVisible = false;
const icon = d => '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+d+'"/></svg>';
const sceneButtons = scenes.map(([name],i) => {
  const btn = document.createElement('button');
  btn.innerHTML = '<img alt="" src="media/'+name.toLowerCase()+'.jpg">'+name;
  btn.addEventListener('click', () => select(i));
  $('.strip').append(btn);
  return btn;
});
function comparison(file,caption,id) {
  const tile = document.createElement('article');
  tile.innerHTML = '<div class="compare">'+
    '<img alt="EffGS · '+caption+'" src="'+file+'-ours.png">'+
    '<img class="before" alt="FastGS · '+caption+'" src="'+file+'-fast.png">'+
    '<img class="gt" alt="Ground truth · '+caption+'" src="'+file+'-gt.png">'+
    '<span class="badge">FastGS</span><span class="badge right">EffGS (Ours)</span>'+
    '<span class="line">'+icon('M9 6l-6 6 6 6m6-12 6 6-6 6')+'</span>'+
    '<input type="range" min="0" max="100" value="50" aria-label="FastGS share of '+caption+'">'+
    '</div><div class="foot"><span><b>'+caption+'</b><span class="frame">'+id+'</span></span>'+
    '<button aria-pressed="false">'+icon('M2 12q10-15 20 0-10 15-20 0z M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0')+'<span>Ground truth</span></button></div>';
  const cmp=tile.firstElementChild, slider=tile.querySelector('input'), gt=tile.querySelector('button');
  function split(){
    cmp.style.setProperty('--at',slider.value+'%');
    cmp.querySelector('.badge').hidden=slider.value<28;
    cmp.querySelector('.right').hidden=slider.value>60;
    slider.setAttribute('aria-valuetext',slider.value+'% FastGS, '+(100-slider.value)+'% EffGS');
  }
  slider.addEventListener('input',split);
  split();
  gt.addEventListener('click',()=>{
    const on=cmp.classList.toggle('truth');
    gt.setAttribute('aria-pressed',on);
    gt.lastElementChild.textContent=on?'Compare':'Ground truth';
  });
  return tile;
}
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
function select(i,first=false){
  current=(i+scenes.length)%scenes.length;
  const [name,h]=scenes[current], file='media/'+name.toLowerCase();
  sceneButtons.forEach((btn,j)=>btn.setAttribute('aria-pressed',current===j));
  $('#dataset').innerHTML='<b>'+name+'</b> · '+(current>=2?'Mip-NeRF 360':'Mill-19');
  const pos=$('#comparisons').getBoundingClientRect().top;
  screenBox.style.aspectRatio='1920 / '+h;
  if(!first && pos<window.innerHeight*.4){
    const diff=$('#comparisons').getBoundingClientRect().top-pos;
    if(diff)window.scrollBy({top:diff,behavior:'instant'});
  }
  if(!first){
    video.poster=file+'.jpg';
    video.src=file+'.mp4';
    video.setAttribute('aria-label','Camera path comparison of '+name);
  }
  video.playbackRate=speed;
  resumeWhenVisible=!reduced && screenBox.getBoundingClientRect().bottom<=0;
  if(!reduced && !resumeWhenVisible)video.play().catch(updatePlay);
  updatePlay();
}
function toggle(){resumeWhenVisible=false;if(video.paused)video.play().catch(updatePlay);else video.pause()}
function updatePlay(){
  const paused=video.paused;
  screenBox.classList.toggle('paused',paused);
  $('#play').setAttribute('aria-label',paused?'Play':'Pause');
  $('#play svg path').setAttribute('d',paused?'M6 3l15 9-15 9z':'M5 4h5v16H5zM14 4h5v16h-5z');
}
function updatePosition(){
  const formatTime=t=>'0:'+String(Math.floor(t)).padStart(2,'0');
  seek.max=video.duration||12;
  seek.value=video.currentTime;
  seek.style.setProperty('--p',seek.value/seek.max*100+'%');
  $('#clock').textContent=formatTime(+seek.value)+' / '+formatTime(+seek.max);
}
video.controls=false;
$('.controls').hidden=false;
video.addEventListener('click',toggle);
$('#play').onclick=toggle;
video.onplay=video.onpause=updatePlay;
video.ontimeupdate=video.onloadedmetadata=updatePosition;
seek.oninput=()=>{video.currentTime=+seek.value;updatePosition()};
$('#speed').onclick=()=>{
  speed=speed===1 ? 0.5 : speed===0.5 ? 0.25 : 1;
  video.playbackRate=speed;
  $('#speed').textContent=speed+'×';
};
$('#full').onclick=async()=>{
  if(document.fullscreenElement)return document.exitFullscreen();
  if(screenBox.requestFullscreen){
    try{await screenBox.requestFullscreen();return}catch{}
  }
  screenBox.classList.toggle('expanded');
};
document.addEventListener('keydown',e=>{if(e.key==='Escape')screenBox.classList.remove('expanded')});
$('#copy').onclick=async()=>{
  const content=$('code').textContent;
  let ok=false;
  try{await navigator.clipboard.writeText(content);ok=true}catch{
    const r=document.createRange();
    r.selectNodeContents($('code'));
    const sel=window.getSelection();
    sel.removeAllRanges();sel.addRange(r);
    ok=document.execCommand('copy');
    if(ok)sel.removeAllRanges();
  }
  $('#copy span').textContent=ok?'Copied':'Select and copy';
  setTimeout(()=>$('#copy span').textContent='Copy',2000);
};
$('.pair').append(...crops.map(([file,scene,id])=>comparison('media/'+file,scene,id)));
select(0,true);
new IntersectionObserver(([entry])=>{
  if(!entry.isIntersecting && !video.paused){
    resumeWhenVisible=true;
    video.pause();
  }else if(entry.isIntersecting && resumeWhenVisible){
    resumeWhenVisible=false;
    video.play().catch(updatePlay);
  }
}).observe(screenBox);

