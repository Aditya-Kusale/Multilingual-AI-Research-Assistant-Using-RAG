// Run against a local Streamlit server with the echo provider.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');

(async () => {
  const b = await chromium.launch({executablePath:process.env.CHROMIUM_PATH});
  try {
    const page = await b.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto(process.env.POLYGLOT_URL || 'http://127.0.0.1:8501');
    const ui = page.locator('#workspace');
    const at = selector => ui.locator(selector);
    await at('.book').first().waitFor();
    assert.equal(await at('.book').count(), 4);
    assert.equal(await at('main, [role=main]').count(), 0);
    await at('[role=region][aria-label="Research workspace"]').waitFor();
    assert.match(await at('.mode').innerText(), /Source extracts/);
    const fits = async () => assert(await ui.evaluate(el => el.scrollWidth <= el.clientWidth));
    for (const width of [1440,390,320,768]) {
      await page.setViewportSize({width,height:950});
      await fits();
      if (width === 320 || width === 768) continue;
      await at('#limit').selectOption('3');
      for (const [i,code] of Object.entries(['en','fr','hi','zh'])) {
        await at('.examples button').nth(Number(i)).click();
        const query = await at('#question').inputValue();
        await at('.primary').click();
        await at('#result details').first().waitFor();
        assert.equal(await at('.query').innerText(), query);
        assert((await at('details').count()) <= 3);
        assert((await at('details p[lang=' + code + ']').count()) > 0);
        await fits();
        if (code === 'en') {
          const download = page.waitForEvent('download');
          await at('#result').getByText('Download notes').click();
          const notes = await fs.readFile(await (await download).path(),'utf8');
          assert(notes.includes(query) && notes.includes('[C1]') && notes.includes('0.87'));
        }
        await at('.heading button').click();
      }
      for (const book of await at('.book').all()) {
        const title = await book.locator('b').innerText();
        await book.press('Enter');
        await at('#result details').first().waitFor();
        assert.equal(await at('#result h2').innerText(), title);
        const lang = await book.locator('b').getAttribute('lang');
        assert.equal(await at('#result h2').getAttribute('lang'), lang);
        assert.equal(await at('#result summary').first().getAttribute('lang'), lang);
        await fits();
        await at('.heading button').press('Enter');
        assert(await book.evaluate(el => el.matches(':focus')), 'Return focus to the opened book');
      }
      await at('#question').fill('  ');
      await at('.primary').click();
      assert.match(await at('#status').innerText(), /Enter a question/);
      if ((await at('.mode').innerText()).includes('Offline search')) {
        await at('#question').fill('zzzxqv987654321');
        await at('.primary').click();
        await at('.warning').waitFor();
        assert.match(await at('.warning').innerText(), /No matching passages.*source language/);
        await at('.heading button').click();
      }
      console.log('Passed at',width);
    }
    assert.deepEqual(errors,[]);
  } finally {
    await b.close();
  }
})();
