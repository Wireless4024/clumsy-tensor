import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';

export async function check(origin, log) {
    const line = (await readFile(log, 'utf8')).match(/MESH_REFERENCE=(.+)$/m);
    assert(line, 'Missing MESH_REFERENCE in the native test log');
    const reference = JSON.parse(line[1]);
    const {chromium} = createRequire(import.meta.url)(process.env.CLUMSY_PLAYWRIGHT || 'playwright');
    const browsers = [];
    async function launch() {
        const browser = await chromium.launch();
        browsers.push(browser);
        return browser;
    }
    async function run(browser, mode) {
        const page = await browser.newPage();
        let workers = 0;
        page.on('worker', () => workers++);
        await page.goto(`${origin}/?mode=${mode}`);
        await page.waitForFunction(() => window.mesh?.then(result => !!result), null, {timeout: 90000});
        const result = await page.evaluate(() => window.mesh);
        assert(!result.error, result.error);
        assert.equal(workers, mode === 'workers' ? 2 : 1);
        await page.close();
        return result;
    }
    function compare(mode, reports) {
        assert.deepEqual(reports.flatMap(report => report.states), reference);
        if (mode === 'local') {
            assert.equal(reports[0].sent + reports[0].received, 0);
        } else {
            for (const [i, report] of reports.entries()) {
                assert(report.sent > 0 && report.sent === reports[1 - i].received);
            }
        }
        console.log(`BROWSER_MESH_PASS ${mode}`, JSON.stringify(reports));
    }
    try {
        const first = await launch();
        console.log('Chromium', first.version());
        compare('local', await run(first, 'local'));
        compare('workers', await run(first, 'workers'));
        const second = await launch(); // Separate browser processes, not two contexts.
        const peers = await Promise.all([run(first, 'peer&replica=0'), run(second, 'peer&replica=1')]);
        compare('peer', peers.flat());
    } finally {
        await Promise.all(browsers.map(browser => browser.close()));
    }
}
