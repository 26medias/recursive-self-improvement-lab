const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const {pathToFileURL}=require('node:url')
const root=path.join(__dirname,'..')
const source=process.argv[2]||pathToFileURL(path.join(root,'Second Seed.html')).href
async function main(){
 const b=await chromium.launch()
 try {
 const p=await b.newPage({reducedMotion:'reduce'})
 const errors=[]
 p.on('pageerror',e=>errors.push(String(e)))
 if(source.startsWith('file:'))p.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())})
 p.setDefaultTimeout(8000)
 const r=await p.goto(source)
 assert.equal(r.status(),200)
 const reference=JSON.parse(fs.readFileSync(path.join(root,'scratch','reference.json')))
 const mismatches=await p.evaluate(ref=>{
  const mismatches=[]
  for(let t=0;t<3;t++)for(let f=0;f<512;f++){
   const a=makeTrial(f,t)
   for(let k=0;k<6;k++){
     a.step(.8)
     const o=a.net.records[k],v=ref[t][f][k]
     if(o.score!==v[0]||o.test!==v[1])mismatches.push([t,f,k,o,v])
     if(!k && o.code!==a.you.records[0].code)throw Error('unmatched first round')
   }
  }
  return mismatches
 },reference)
 console.log('Mismatches across 9,216 rounds:',mismatches.length,mismatches.slice(0,2))
 assert.equal(mismatches.length,0)
 const dir=path.join(root,'shots')
 fs.mkdirSync(dir,{recursive:true})
 for(const [width,height] of [[1440,900],[1024,768],[820,1180],[768,1024],[390,844],[320,710]]){
   await p.setViewportSize({width,height})
   for(const name of ['results','challenge','notebook']){
     await p.click('nav a[href="#'+name+'"]')
     await p.waitForSelector('#'+name+':visible')
     if(name==='results'){
        await p.selectOption('#dataset',{index:0})
        await p.click('[data-view="0"]')
        await p.click('#checkpoints button:last-child')
        assert.equal(await p.innerText('#gain'),'+0.2056')
        const diff=await p.evaluate(()=>Math.max(...[...document.querySelectorAll('#chart circle')].map((c,i)=>{
          const b=c.getBoundingClientRect(),d=document.querySelectorAll('#checkpoints button')[i].getBoundingClientRect()
          return Math.abs(b.x+b.width/2-d.x-d.width/2)
        })))
        assert(diff<2,'misaligned graph '+diff)
     }else if(name==='challenge'){
        await p.selectOption('#task',{index:width%3})
        await p.fill('#family','512')
        await p.press('#family','Tab')
        await p.click('#reset')
        for(let i=0;i<6;i++){
          await p.press('#copy',i%2?'ArrowLeft':'ArrowRight')
          await p.click('#next')
        }
        assert.match(await p.innerText('#message'),/Average test skill/)
     }
     await p.evaluate(()=>window.scrollTo(0,0))
     await p.waitForTimeout(90)
     const overflow=await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth)
     assert(overflow<=1,name+' overflow at '+width+' by '+overflow)
     await p.screenshot({path:path.join(dir,name+'-'+width+'.png'),fullPage:true})
     if(name==='results'){
        await p.click('[data-view="1"]')
        assert.equal(await p.innerText('#gain'),'+0.0056')
        await p.click('[data-view="2"]')
        assert.equal(await p.innerText('#gain'),'+0.0033')
        await p.selectOption('#dataset',{index:2})
        await p.click('[data-view="0"]')
        assert.equal(await p.innerText('#gain'),'−0.0113')
        await p.click('#checkpoints button:first-child')
        assert.equal(await p.innerText('#gain'),'0.0000')
     }else if(name==='challenge'){
       await p.click('#next')
       assert.equal(await p.inputValue('#family'),'1')
     }
   }
   console.log(width,'all three views and interactions passed')
 }
 if(source.startsWith('https:')){
   const missing=await p.goto(new URL('no-such-page',source).href)
   assert.equal(missing.status(),404)
   assert.match(await p.title(),/Page missing/)
 }
 assert.deepEqual(errors,[])
 }finally{await b.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
