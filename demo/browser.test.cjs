// Run against the loopback preview built from the verified validation sample.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const url = process.env.WAFER_URL || "http://127.0.0.1:8741/";
const classes = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "None"];
const ready = page => page.waitForSelector("#status[data-state=live]", {timeout: 49000});

async function checkAll(browser) {
  const page = await browser.newPage({viewport: {width: 1366, height: 900}});
  const requests = [];
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  page.context().on("request", r => requests.push(r.url()));
  await page.goto(url);
  await ready(page);
  assert(requests.includes(url + "dil.onnx"));
  assert(!requests.includes(url + "conv.onnx"));
  const data = await page.evaluate(() => fetch("./examples.json").then(r => r.json()));
  assert.equal(data.cases.length, 27);
  await page.getByText("Compare", {exact: true}).click();
  await ready(page);
  let count = 0;
  for (const mode of ["plain", "tta"]) {
    if (mode === "tta") await page.locator("#tta").click();
    for (let index = 0; index < data.cases.length; index++) {
      if (index % 3 === 0) await page.locator("#gallery button").nth(index / 3).click();
      else await page.locator("#next").click();
      await ready(page);
      const sample = data.cases[index];
      assert.equal(await page.locator("#truth").innerText(), classes[sample.label]);
      assert.equal(await page.locator("#counter").innerText(), "Example " + (index % 3 + 1) + " / 3");
      assert.equal(await page.locator("#result").getAttribute("data-source"), "live");
      for (const key of ["dil", "conv"]) {
        const weights = data.models[key].weights;
        const scores = sample[key][mode].map((p,i) => mode === "plain" ? p : p * weights[i]);
        const best = scores.indexOf(Math.max(...scores));
        const panel = page.locator("[data-model=" + key + "]");
        assert.equal(await panel.locator(".prediction").innerText(), classes[best]);
        assert.equal(await panel.locator(".badge").innerText(), best === sample.label ? "Match" : "Mismatch");
        const bars = await panel.locator("li").evaluateAll(items => items.map(item => [
          item.firstElementChild.textContent, parseFloat(item.querySelector(".track span").style.width) / 100
        ]));
        assert.equal(bars.length, 3);
        for (const [label, p] of bars) {
          assert(Math.abs(sample[key][mode][classes.indexOf(label)] - p) < 0.00005);
        }
        count++;
      }
      if (index % 3 === 2) console.log(count, "decisions verified");
    }
  }
  for (const key of ["dil", "conv"]) {
    assert.equal(requests.filter(r => r === url + key + ".onnx").length, 1);
  }
  assert(requests.every(r => r.startsWith(url)));
  assert.deepEqual(errors, []);
  await page.close();
}

async function audit(page, label) {
  if (!await page.evaluate(() => !!window.axe)) {
    await page.evaluate(fs.readFileSync(require.resolve("axe-core/axe.min.js"), "utf8"));
  }
  const issues = await page.evaluate(async () => {
    const report = await axe.run(document);
    return report.violations.map(v => [v.id, v.nodes.map(n => n.target)]);
  });
  assert.deepEqual(issues, []);
  console.log("axe", label, "passed");
}

async function interaction(browser) {
  const page = await browser.newPage();
  await page.goto(url);
  await ready(page);
  await audit(page, "desktop");
  const press = key => page.keyboard.press(key);
  await press("Tab");
  await press("Tab");
  await press("Enter");
  await page.waitForSelector("#help[open]");
  await audit(page, "guide");
  await press("Escape");
  assert(await page.locator("#guide:focus").count());
  await press("Tab");
  await press("Enter");
  assert.match(await page.locator("#counter").innerText(), /3 \/ 3/);
  await press("Tab");
  await press("Enter");
  await press("Tab");
  await press("Enter");
  await page.waitForSelector("#zoom[open]");
  await audit(page, "enlarged map");
  await press("Escape");
  await press("Tab");
  await press("ArrowRight");
  await ready(page);
  assert.equal(await page.locator(".output").getAttribute("data-model"), "conv");
  await press("ArrowRight");
  await press("Tab");
  await press("Space");
  assert(await page.locator("#tta").isChecked());
  await press("Tab");
  await press("Tab");
  await press("Enter");
  await ready(page);
  assert.equal(await page.locator("#truth").innerText(), "Donut");
  assert.equal(await page.locator(".prediction").count(), 2);
  await audit(page, "comparison");
  await page.locator("#credits").click();
  await page.waitForSelector("#credits-panel[open]");
  await audit(page, "credits");
  const notices = await page.locator("#credits-panel a").evaluateAll(links =>
    links.map(a => a.href).filter(href => href.startsWith(location.origin + "/")));
  assert.equal(notices.length, 5);
  for (const link of notices) {
    const response = await page.request.get(link);
    assert(response.ok() && (await response.text()).length > 500);
  }
  await press("Escape");
  assert(await page.locator("#credits:focus").count());
  for (const width of [320, 360, 390, 430, 768, 781, 820, 1024, 1440]) {
    await page.setViewportSize({width, height: 844});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Overflow at " + width);
  }
  await page.close();
  const mobile = await browser.newPage({isMobile:true,hasTouch:true,viewport:{width:390,height:844}});
  await mobile.goto(url);
  await ready(mobile);
  await mobile.locator("#gallery button").nth(7).tap();
  await mobile.locator("#next").tap();
  await mobile.getByText("Compare", {exact:true}).tap();
  await mobile.locator("#tta").tap();
  await ready(mobile);
  assert.equal(await mobile.locator("#truth").innerText(), "Scratch");
  assert.equal(await mobile.locator("#counter").innerText(), "Example 2 / 3");
  await audit(mobile, "touch");
  await mobile.close();
}

async function fallback(browser) {
  const page = await browser.newPage();
  const path = "**/dil.onnx";
  await page.context().route(path, route => route.abort());
  await page.goto(url);
  await page.waitForSelector("#notice");
  assert.equal(await page.locator("#result").getAttribute("data-source"), "saved");
  assert.equal(await page.locator(".prediction").innerText(), "Center");
  await audit(page, "saved");
  await page.context().unroute(path);
  await page.locator("#retry").click();
  await ready(page);
  assert(await page.locator("#notice").isHidden());
  await page.close();
  const offline = await browser.newPage();
  await offline.addInitScript(() => { window.Worker = undefined; });
  await offline.goto(url);
  await offline.waitForSelector("#notice");
  await offline.locator("#next").click();
  await offline.getByText("Compare", {exact:true}).click();
  assert.deepEqual(await offline.locator(".prediction").allInnerTexts(), ["None", "Center"]);
  await offline.locator("#tta").click();
  assert.equal(await offline.locator("#result").getAttribute("data-source"), "saved");
  await offline.close();
  const missing = await browser.newPage();
  await missing.route("**/examples.json", route => route.abort());
  await missing.goto(url);
  await missing.waitForSelector("#error");
  assert(await missing.locator("#workspace").isHidden());
  await missing.close();
  console.log("Fallback, retry and missing data passed");
}

(async () => {
  const browser = await chromium.launch({
    ...(process.env.EDGE_PATH ? {executablePath:process.env.EDGE_PATH} : {channel:"msedge"}),
    headless:true, args:["--disable-background-networking","--disable-sync","--no-first-run"]
  });
  try {
    console.log("Edge", browser.version());
    if (!process.argv.includes("--interaction-only")) await checkAll(browser);
    if (!process.argv.includes("--predictions-only")) {
      await interaction(browser);
      await fallback(browser);
    }
    console.log("Browser checks passed");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
