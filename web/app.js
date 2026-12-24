const $=id=>document.getElementById(id)
const tabs=['results','challenge','notebook']
let view=0, point=6
const ticks=[0,1,2,4,8,16,32]
const labels=['Search ability','Feedback','Teaching ability']
const sign=(x,n=4)=>(Math.abs(x)<.5*10**-n?'':x<0?'−':'+')+Math.abs(x).toFixed(n)

function paintPlant(){
  const c=$('plant').getContext('2d')
  let r=31
  const rand=()=>((r=Math.imul(r,1664525)+1013904223>>>0)/4294967296)
  function leaf(x,y,theta,size,color){
    c.save(); c.translate(x,y);c.rotate(theta);c.scale(size,size)
    const bend=rand()*.2-.1, width=.05+rand()*.042
    c.beginPath();c.moveTo(0,0);c.quadraticCurveTo(.35,bend-2*width,1,bend)
    c.quadraticCurveTo(.46,bend+1.5*width,0,0);c.closePath();c.fillStyle=color;c.fill()
    c.clip()
    c.strokeStyle='#edf4c6a6';c.lineWidth=.006
    c.beginPath();c.moveTo(0,0);c.quadraticCurveTo(.45,bend,1,bend);c.stroke()
    for(let j=0;j<21;j++){
      const p=j/22,h=bend*p*(2-p)
      c.lineWidth=.002+rand()*.003
      c.beginPath();c.moveTo(p,h);c.lineTo(p+.19,h-.15);c.moveTo(p,h);c.lineTo(p+.16,h+.13);c.stroke()
    }
    c.restore()
  }
  function frond(x,y,theta,len,turn,W,n,colors){
    c.save();c.translate(x,y);c.rotate(theta)
    let a=0,b=0
    for(let j=0;j<n;j++){
      const f=j/n,ang=f*turn
      c.strokeStyle=colors[0];c.lineWidth=(1-f)*6+1;c.lineCap='round'
      c.beginPath();c.moveTo(a,b);a+=Math.cos(ang)*len/n;b+=Math.sin(ang)*len/n;c.lineTo(a,b);c.stroke()
      if(f<.15)continue
      for(const side of [1,-1]){
        const l=(.9+.18*rand())*Math.pow(1-f,.63)*W*(f<.28?.6+f:1)
        leaf(a,b+side*3,ang+side*(1.18-f*.67+rand()*.14),l,colors[(j+(side===1?1:0))%colors.length])
      }
    }
    leaf(a,b,turn,33,colors[1]);c.restore()
  }
  c.fillStyle='#e7ebd5'
  c.beginPath();c.arc(645,330,299,0,Math.PI*2);c.fill()
  for(let i=0;i<3900;i++){
    const t=i*2.3999632,r=Math.sqrt(i)*5.1
    c.fillStyle='rgba(54,99,52,'+(.06+rand()*.23)+')'
    c.beginPath();c.arc(645+r*Math.cos(t),330+r*Math.sin(t),.6+rand()*1.4,0,6.284);c.fill()
  }
  const light=['#7a9238','#a2b456','#93a949','#bdc966'],deep=['#184d36','#286a46','#24533d','#3c784a']
  frond(524,646,-2.28,587,-.66,134,26,light)
  frond(544,649,-1.57,664,.79,166,29,deep)
  frond(551,650,-.97,569,.82,125,23,['#4d803d','#34805a','#527d33','#749a46'])
  frond(522,652,-2.68,417,-.65,87,21,deep)
  frond(566,658,-.36,345,.26,65,19,light)
  for(let i=0;i<56;i++){
    const x=225+Math.sin(i*1.7)*120+i*10,y=140+Math.cos(i*1.41)*80
    c.fillStyle=i%5?'#ba582b':'#c19942';c.beginPath();c.arc(x,y,rand()*5+1,0,6.284);c.fill()
  }
}

function go(){
  let tab=location.hash.slice(1)
  if(tab==='main'){ $('main').focus();return }
  if(!tabs.includes(tab))tab='results'
  for(const name of tabs)$(name).hidden=name!==tab
  document.querySelectorAll('nav a').forEach(a=>{
    if(a.hash==='#'+tab)a.setAttribute('aria-current','page')
    else a.removeAttribute('aria-current')
  })
  if(tab==='results')draw()
  window.scrollTo(0,0)
}
function draw(){
  if($('results').hidden)return
  const dataset=$('dataset').selectedIndex,rows=study.views[view].map(r=>r[dataset])
  const [avg,low,high,first,second]=rows[point]
  const name=$('dataset').value.toLowerCase()
  $('gain').textContent=sign(avg)
  $('ci').textContent='95% interval  '+sign(low)+' to '+sign(high)
  document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.view===view))
  const btns=[...$('checkpoints').children]
  btns.forEach((b,i)=>b.setAttribute('aria-pressed',i===point))
  const axis=$('chart').getBoundingClientRect()
  const w=axis.width,h=axis.height
  const lo=Math.min(0,...rows.map(r=>r[1])),hi=Math.max(0,...rows.map(r=>r[2]))
  const unit=10**Math.floor(Math.log10((hi-lo)/4))
  const step=[1,2,2.5,5,10].map(t=>t*unit).find(t=>t>=(hi-lo)/4)
  const from=Math.floor(lo/step),to=Math.ceil(hi/step)
  const X=btns.map(b=>b.getBoundingClientRect().left+b.offsetWidth/2-axis.x)
  const Y=v=>12+(to-v/step)/(to-from)*(h-24)
  let svg='<svg role="img" aria-label="'+labels[view]+', generation '+ticks[point]+', difference '+avg.toFixed(4)+'" viewBox="0 0 '+w+' '+h+'">'
  for(let i=from;i<=to;i++){
    const y=Y(i*step)
    svg+='<text x="0" y="'+(y+4)+'" fill="#c2ddcd" style="font:11px monospace">'+(i===0?'0':Number((i*step).toPrecision(3)))+'</text>'
    svg+='<path d="M'+X[0]+' '+y+' H'+X[6]+'" stroke="#cdf0d3" stroke-opacity="'+(i===0?.58:.19)+'" '+(i?'':'stroke-dasharray="5 4"')+'/>'
  }
  const coords=n=>rows.map((r,i)=>X[i]+','+Y(r[n]))
  svg+='<polygon points="'+coords(1).concat(coords(2).reverse()).join(' ')+'" fill="#dcfca0" opacity=".20"/>'
  svg+='<polyline fill="none" points="'+coords(0).join(' ')+'" stroke="#d4f58c" stroke-width="2.6" stroke-linejoin="round"/>'
  svg+='<path d="M'+X[point]+' 3 V'+h+'" stroke="#ffb17b" stroke-dasharray="3 5"/>'
  rows.forEach((row,i)=>{
    const on=i===point
    svg+='<circle cx="'+X[i]+'" cy="'+Y(row[0])+'" r="'+(on?6:4.2)+'" fill="'+(on?'#ffb17b':'#d4f58c')+'" stroke="#0f392f" stroke-width="2"/>'
    svg+='<rect x="'+(X[i]-18)+'" width="36" height="'+h+'" data-pt="'+i+'" fill="transparent" style="cursor:pointer"><title>Generation '+ticks[i]+' · '+sign(row[0])+'</title></rect>'
  })
  $('chart').innerHTML=svg+'</svg>'
  const outcome=low>0?'The interval is above zero.':high<0?'The interval is below zero.':'The interval includes zero.'
  const subject=['the descendant outscored the founder','the live group outscored the frozen group','the descendant’s pupil outscored the founder’s pupil'][view]
  $('meaning').textContent=['Did search improve?','Did feedback help?','Did teaching improve?'][view]
  const what=['Both rules get 48 attempts to find a good classifier.','Both branches keep their best researcher. Only the live branch lets each winner propose successors.','The two teachers direct identical fresh pupils on separate training problems. We score the pupils after eight generations.'][view]
  const tie=point===0?'Both sides started identically.':point===1&&view===1?'Both branches draw the same first batch before a winner takes over.':outcome
  $('explain').textContent=what+' A positive value means '+subject+'. On '+name+' at generation '+ticks[point]+', the scores are '+first.toFixed(4)+' and '+second.toFixed(4)+' out of 100. '+tie
}
ticks.forEach((g,i)=>{
  const b=document.createElement('button'); b.textContent=g;b.setAttribute('aria-label','Generation '+g)
  b.onclick=()=>{point=i;draw()};$('checkpoints').append(b)
})
$('chart').onclick=e=>{if(e.target.hasAttribute('data-pt')){point=+e.target.dataset.pt;draw()}}
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{view=+b.dataset.view;draw()})
$('dataset').onchange=draw
window.addEventListener('resize',draw)
new ResizeObserver(draw).observe($('chart'))
window.addEventListener('hashchange',go)
// One stream, first split, chosen family. Same 24-bit draws as seed.cpp.
const tables=new Float32Array(Uint8Array.from(atob(study.tables),c=>c.charCodeAt(0)).buffer)
function makeTrial(family,task){
  let s=study.seeds[family]
  for(let i=0;i<=task*4*32;i++)s=(Math.imul(s,1664525)+1013904223)>>>0
  if(!s)s=1
  const rng=()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return (s>>>8)/16777216}
  const weights=Array.from({length:12},(_,i)=>Math.floor(study.weights[family]/16**i)%16*.5-3.75)
  const player=()=>({records:[],best:-1,p:Array(12).fill(.5),score:-1})
  const you=player(),net=player()
  const val=i=>tables[task*8192+i],test=i=>tables[task*8192+4096+i]
  const bit=(n,j)=>2*((n>>j)&1)-1
  function advance(side,noise,rate){
    const ids=noise.map(rand=>rand.reduce((id,r,j)=>id+((r<side.p[j])<<j),0))
    ids.sort((a,b)=>val(b)-val(a))
    if(val(ids[0])>side.score){side.best=ids[0];side.score=val(side.best)}
    side.records.push({code:side.best,score:side.score,test:test(side.best)})
    if(side===you)return
    side.p=side.p.map((p,j)=>{
      const a=ids.map(i=>bit(i,j))
      const inputs=[2*p-1,(a[0]+a[1])/2,a[0],bit(side.best,j),a.reduce((v,x,i)=>v+(i<4?x:-x),0)/8]
      const h=k=>Math.tanh(inputs.reduce((v,x,i)=>v+x*weights[i+k],0))
      return .04+.92/(1+Math.exp(-h(0)*weights[10]-h(5)*weights[11]))
    })
  }
  return {you,net,step(rate){
    if(you.records.length===6)return
    const noise=Array.from({length:8},()=>Array.from({length:12},rng))
    if(you.best>=0)you.p=you.p.map((_,i)=>bit(you.best,i)>0?rate:1-rate)
    advance(you,noise,rate);advance(net,noise)
  }}
}
let trial
const number=x=>(x*100).toFixed(3)
const avg=s=>s.records.reduce((v,row)=>v+row.test,0)/s.records.length
function setRate(){
  const p=+$('copy').value
  $('rate').textContent=p+'%'
  $('changes').textContent='Expect '+(12*(1-p/100)).toFixed(2)+' changes per 12-switch recipe. Each round tests eight recipes.'
}
function paintTrial(){
  const {you,net}=trial,k=you.records.length,done=k===6
  $('round').textContent='Round '+k+' / 6 · Validation skill'
  let html='<div class="trial"><span class="index"></span><span class="series">You</span><span class="series">Generation 32</span></div>'
  for(let i=0;i<6;i++){
    html+='<div class="trial"><span class="index">'+(i+1)+'</span>'
    for(const side of [you,net]){
      const row=side.records[i]
      const bits=row?Array.from({length:12},(_,j)=>row.code>>j&1):[]
      html+='<div class="series"><span class="bits" title="Recipe '+bits.join('')+'">'+bits.map(bit=>'<i class="'+(bit?'on':'')+'"></i>').join('')+'</span>'+(row?number(row.score):'—')+'</div>'
    }
    html+='</div>'
  }
  $('ledger').innerHTML=html
  $('copy').disabled=done
  $('next').textContent=done?'Try another family':'Play round '+(k+1)
  let msg='The first round is random for both sides. Your setting applies from round two.'
  if(done){
    const x=avg(you),y=avg(net)
    msg=(x===y?'Tie.':x>y?'You win.':'Generation 32 wins.')+' Average test skill was '+number(x)+' for you and '+number(y)+' for the network. This is one trial.'
  }else if(k===1)msg='You started with the same eight recipes. Now choose how much to change.'
  else if(k>1)msg='You can adjust your rate before each round. Test scores stay hidden until the end.'
  $('message').textContent=msg
}
function reset(){
  const id=Math.max(1,Math.min(512,Math.trunc(+$('family').value)||1))
  $('family').value=id;trial=makeTrial(id-1,$('task').selectedIndex);paintTrial()
}
$('copy').oninput=setRate
$('next').onclick=()=>{
  if(trial.you.records.length===6){$('family').value=+$('family').value%512+1;reset()}
  else {trial.step(+$('copy').value/100);paintTrial()}
}
$('task').onchange=reset
$('family').onchange=reset
$('reset').onclick=reset
setRate();reset();paintPlant();go()
