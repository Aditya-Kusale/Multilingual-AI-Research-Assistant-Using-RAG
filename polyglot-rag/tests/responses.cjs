// Exercise generated answers and failure paths without a provider or API key.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const asset = name => path.join(__dirname, '..', 'app', name);
const source = fs.readFileSync(asset('workspace.js')).toString('base64');
const passage = {title:'Study', text:'Original evidence', language:'en',
  marker:'C1', file:'study.txt', score:0.5};
const result = {question:'First question', answer:'Finding [C1]', contexts:[passage]};

async function exercise(browser, width) {
  const page = await browser.newPage({viewport:{width,height:850}});
  page.setDefaultTimeout(4000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.setContent('<div id="workspace"></div>');
  await page.addStyleTag({path:asset('workspace.css')});
  await page.evaluate(async code => {
    const {default: render} = await import('data:text/javascript;base64,' + code);
    const data = {documents:[{id:'doc', title:'Study', language:'en', count:1}],
      languages:{en:'English'}, provider:'fixture', extracts:false};
    let id = 0;
    window.respond = payload => {
      data.response = payload && {...payload,id:++id};
      render({parentElement:document.body,data,setTriggerValue:()=>{}});
    };
    window.respond();
  }, source);
  const respond = payload => page.evaluate(data=>window.respond(data),payload);
  const focused = selector => page.locator(selector).evaluate(el=>el.matches(':focus'));
  await page.fill('#question', result.question);
  await page.click('.primary');
  await respond({result});
  await page.click('.cite');
  assert(await focused('summary'));
  await page.fill('#question','Different question');
  await page.click('.primary');
  assert(await page.isHidden('#result'));
  await respond({error:'Could not complete this request.'});
  assert.equal(await page.locator('#result details').count(),0,'Discard stale evidence after failure');
  assert.equal(await page.getByText('Download notes').count(),0);
  assert(await focused('#question'));
  assert.equal(await page.inputValue('#question'),'Different question');
  assert.match(await page.innerText('#status'),/Could not complete/);
  await page.click('.primary');
  await respond({result:{...result,question:'Different question',answer:'  '}});
  assert.equal(await page.locator('.answer').count(),0);
  assert.match(await page.innerText('.warning'),/No answer/);
  assert.match(await page.innerText('details'),/Original evidence/);
  await page.locator('.book').press('Enter');
  await respond({error:'Could not open this source.'});
  assert.match(await page.innerText('.warning'),/Could not open/);
  assert(await focused('#result'));
  await page.click('.heading button');
  assert(await focused('.book'));
  await page.locator('.book').press('Enter');
  await respond({passages:[]});
  assert.match(await page.innerText('.warning'),/No passages/);
  await page.click('.heading button');
  assert(await focused('.book'));
  assert.deepEqual(errors,[]);
  await page.close();
  console.log('Response recovery passed at',width);
}

(async()=>{
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH});
  try {
    for (const width of [1440,390,320]) await exercise(browser,width);
  } finally {
    await browser.close();
  }
})();
