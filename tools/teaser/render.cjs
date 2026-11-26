const {chromium}=require('playwright');
const path=require('node:path');
const {spawn}=require('node:child_process');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.TEASER_CHROME_PATH || chromium.executablePath(),headless:true,args:['--no-sandbox','--disable-dev-shm-usage','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
 const page=await browser.newPage({viewport:{width:1280,height:626},deviceScaleFactor:1});
 const errors=[];
 page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
 page.on('console',m=>{if(m.type()==='error')console.error(m.text())});
 await page.goto(process.env.TEASER_RENDER_URL || 'http://127.0.0.1:8001/',{waitUntil:'networkidle'});
 await page.waitForFunction(()=>window.teaserReady,{},{timeout:60000});
 for(const t of [0,2.5,5,7.5,10]){
  await page.evaluate(t=>window.renderFrame(t),t);
  await page.screenshot({path:path.join(__dirname,`sample-${t}.png`)});
 }
 if(process.argv.includes('--video')){
  const ffmpeg=spawn(process.env.TEASER_FFMPEG_PATH || 'ffmpeg',['-hide_banner','-loglevel','error','-y','-f','image2pipe','-framerate','24','-vcodec','png','-i','-','-an','-c:v','libx264','-preset','slow','-crf','24','-maxrate','4500k','-bufsize','9000k','-pix_fmt','yuv420p','-movflags','+faststart',path.join(__dirname,'driverender-teaser.mp4')]);
  let stderr='';ffmpeg.stderr.on('data',d=>stderr+=d);
  const done=new Promise((resolve,reject)=>{ffmpeg.on('error',reject);ffmpeg.on('close',code=>code===0?resolve():reject(new Error(stderr)))});
  for(let i=0;i<240;i++){
   const png=await page.evaluate(t=>{window.renderFrame(t);return document.querySelector('canvas').toDataURL('image/png').split(',')[1]},i/24);
   if(!ffmpeg.stdin.write(Buffer.from(png,'base64')))await new Promise(r=>ffmpeg.stdin.once('drain',r));
   if(i%48===0)console.log(`Rendered ${i}/240 frames`);
  }
  ffmpeg.stdin.end();await done;
 }
 await browser.close();
 if(errors.length)throw new Error(errors.join('\n'));
 console.log('Rendered successfully');
})().catch(e=>{console.error(e);process.exit(1)});
