import {chromium} from 'playwright';

const browser=await chromium.launch({headless:true,args:['--enable-unsafe-swiftshader','--disable-dev-shm-usage']});
const page=await browser.newPage({viewport:{width:1280,height:800}});
const errors=[];
page.on('pageerror',e=>errors.push(e.message));
try{
  await page.goto('http://127.0.0.1:4173/boxing.html');
  await page.waitForFunction(()=>!document.querySelector('#start').disabled,null,{timeout:120000});
  await page.locator('#start').click();
  await page.waitForFunction(()=>parseFloat(document.querySelector('#clock').textContent)>1,null,{timeout:60000});
  if(errors.length)throw Error(errors.join('\n'));
  await page.screenshot({path:'boxing-smoke.png'});
  console.log('BOXING: published actor loaded automatically and advanced >1 second');
}finally{await browser.close();}
