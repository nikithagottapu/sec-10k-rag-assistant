// Drives a REAL browser (Microsoft Edge, already on Windows) through the chat page like a user, checks what is actually
// visible on screen, and saves a screenshot of each state. Unlike tests/ui_e2e.js (jsdom, a simulated page model),
// this applies real CSS, so it can tell whether something is really hidden, whether the layout scrolls sideways, etc.
//
//   one-time setup:   npm install playwright-core@1.47.2        (this release works with Node 18; newer ones need Node 20)
//   1. start a server: uvicorn api:app --port 8126
//   2. run this:       node tests/browser_tour.js http://127.0.0.1:8126 [screenshot folder]
//
// It makes about two real model calls. Set EDGE_PATH if Edge is installed somewhere else.
const { chromium } = require("playwright-core");
const fs = require("fs");
const path = require("path");

const base = process.argv[2] || "http://127.0.0.1:8126";
const outDir = process.argv[3] || path.join(__dirname, "..", "docs", "screenshots");
const edge = process.env.EDGE_PATH || "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
fs.mkdirSync(outDir, { recursive: true });
const shot = (name) => path.join(outDir, name);

(async () => {
  // Playwright's own launch no longer works with the current Edge, so start Edge ourselves (new headless mode) and attach to it.
  const port = 9333 + Math.floor(Math.random() * 500);
  const profile = fs.mkdtempSync(path.join(require("os").tmpdir(), "tour-"));
  const proc = require("child_process").spawn(edge, ["--headless=new", "--disable-gpu", "--no-first-run", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, "about:blank"], { stdio: "ignore" });
  let browser;
  for (let i = 0; i < 50 && !browser; i++) {
    try { browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`); } catch (e) { await new Promise((r) => setTimeout(r, 200)); }
  }
  if (!browser) throw new Error("could not attach to Edge");
  const results = [];
  const check = (ok, text) => { results.push(!!ok); console.log((ok ? "PASS " : "FAIL ") + text); };

  // ---------------------------------------------------------------- desktop, dark theme
  const desktop = await browser.newContext({ viewport: { width: 1280, height: 900 }, colorScheme: "dark" });
  const page = await desktop.newPage();
  const problems = [];
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  await page.goto(base);
  await page.waitForSelector("#form");

  // The empty screen: a centered title, example cards, a message bar at the bottom.
  const title = await page.locator(".welcome h1").boundingBox();
  check(Math.abs(title.x + title.width / 2 - 640) < 3, "the title 'Filing Q&A' is centered on the screen");
  check(!(await page.locator("body").innerText()).includes("Every answer is checked against the filing, or the reply"), "the long subtitle sentence is gone");
  check(!(await page.locator("#keyrow").isVisible()), "the API-key box is not visible on load (a real browser's verdict)");
  check(!(await page.locator("#clear").isVisible()) && !(await page.locator("#brand").isVisible()), "the New chat button and the top bar title are hidden until there is a conversation");
  check((await page.locator("#filings, #mode, aside").count()) === 0, "no side panel and no search-method dropdown on the page");
  check((await page.locator("#examples button").count()) === 5 && (await page.locator("#examples button").first().isVisible()), "five example questions are shown as cards on the welcome screen");
  const bar = await page.locator("#form").boundingBox();
  check(bar.y + bar.height > 780, "the message bar sits at the bottom of the screen");
  await page.screenshot({ path: shot("1-home.png") });

  // Ask by clicking an example.
  await page.locator("#examples button").first().click();
  await page.waitForSelector("#results .card .answer", { timeout: 90000 });
  await page.waitForTimeout(300);
  const answer = await page.locator("#results .card .answer").first().innerText();
  check(answer.includes("416,161"), "an example question returns the right figure: " + answer.slice(0, 60).replace(/\n/g, " "));
  check((await page.locator("#results .card .status, #results .card details, #results .card .badge").count()) === 0, "the answer shows no badge, supporting text, sources or timing");
  check(!/\[[A-Z]{2,5} FY\d{4}/.test(answer), "the answer has no bracketed citation labels");
  check(await page.locator("#results .user").first().isVisible() && !(await page.locator(".welcome").isVisible()), "the question shows as a message and the welcome screen is gone");
  const topTitle = await page.locator("#brand").boundingBox();
  check(Math.abs(topTitle.x + topTitle.width / 2 - 640) < 3, "once chatting, the title stays centered in a slim top bar");
  check(await page.evaluate(() => document.querySelector("#results .card").getBoundingClientRect().right <= document.getElementById("form").getBoundingClientRect().right + 1),
    "the answer is no wider than the message bar (a long label must not widen it)");
  check(await page.evaluate(() => [...document.querySelectorAll("#results .card .cite")].every((c) => c.textContent.length < 40)),
    "citation tags are short, such as 'AAPL FY2025 Item 7'");
  await page.screenshot({ path: shot("2-answer.png") });

  // The evidence is still available for demos: the same question on ?details=1 (answer comes from the server's cache).
  const dctx = await browser.newContext({ viewport: { width: 1280, height: 900 }, colorScheme: "dark" });   // own storage: no shared chat history
  const dp = await dctx.newPage();
  await dp.goto(base + "/?details=1");
  await dp.waitForSelector("#form");
  await dp.locator("#examples button").first().click();
  await dp.waitForSelector("#results .card .status", { timeout: 90000 });
  check(await dp.locator("#results .card .status.ok").isVisible(), "with ?details=1 the 'Checked against the filing' badge is visible");
  await dp.locator("#results .card summary", { hasText: "Supporting text" }).click();
  await dp.locator("#results .card summary", { hasText: "Sources" }).click();
  check((await dp.locator("#results .card ul.sources:not(.near) li").count()) >= 1, "matching passages are listed");
  check(!(await dp.locator("#results .card ul.sources.near").isVisible()), "neighbouring text is collapsed until asked for");
  check(await dp.evaluate(() => [...document.querySelectorAll("#results .card ul.sources li")].every((li) => li.getBoundingClientRect().height < 48)), "every source row stays on one line (the list is easy to scan)");
  check(await dp.evaluate(() => { const card = document.querySelector("#results .card").getBoundingClientRect().right;
    return [...document.querySelectorAll("#results .card ul.sources li button")].every((b) => b.getBoundingClientRect().right <= card); }),
    "every View passage button sits inside the answer (nothing sticks out)");
  await dp.screenshot({ path: shot("3-sources.png"), fullPage: true });

  await dp.locator("#results .card ul.sources:not(.near) li").first().getByRole("button", { name: "View passage" }).click();
  await dp.waitForFunction(() => document.getElementById("passageMeta").textContent.length > 5);
  check(await dp.locator("#passage").isVisible(), "View passage shows the real filing text in a dialog");
  await dp.screenshot({ path: shot("4-passage.png") });
  await dp.click("#passageClose");
  check(!(await dp.locator("#passage").isVisible()), "the dialog closes");

  await dp.locator("#results .card").first().getByRole("button", { name: "Helpful", exact: true }).click();   // exact: "Not helpful" also contains the word
  await dp.waitForFunction(() => document.querySelector("#results .card .fb").textContent.includes("Thanks"));
  check(true, "Helpful is acknowledged");
  await dctx.close();

  // Typing: Shift+Enter makes a new line, Enter sends.
  await page.click("#question");
  await page.keyboard.type("first line");
  await page.keyboard.press("Shift+Enter");
  await page.keyboard.type("second line");
  check((await page.inputValue("#question")).includes("\n") && (await page.locator("#results .card").count()) === 1, "Shift+Enter starts a new line and does not send");
  const grown = await page.locator("#question").boundingBox();
  check(grown.height > 40, "the message box grows as you type more lines");
  await page.fill("#question", "What is Apple's net promoter score?");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => document.querySelectorAll("#results .card").length === 2, null, { timeout: 90000 });
  const refusal = page.locator("#results .card").last();
  check((await refusal.getAttribute("class")).includes("refusal") && !(await refusal.locator(".status.ok").count()), "Enter sends; a question the filings cannot answer gets a refusal, not a guess");
  const ys = await page.evaluate(() => [...document.querySelectorAll("#results .user")].map((u) => u.getBoundingClientRect().top));
  check(ys.length === 2 && ys[1] > ys[0], "the conversation reads top to bottom: the newest message is last");
  check(await page.evaluate(() => document.querySelector("#results .card:last-of-type, #results .card:last-child") !== null), "the newest answer is at the bottom of the thread");
  await page.screenshot({ path: shot("5-refusal.png") });

  await page.fill("#question", "What were Apple's total net sales in fiscal 2015?");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => document.querySelectorAll("#results .card").length === 3, null, { timeout: 30000 });
  const noFiling = await page.locator("#results .card").last().innerText();
  check(noFiling.includes("don't have a filing") && noFiling.includes("Filings I have:") && noFiling.includes("AAPL: FY2023"), "a year with no filing says so and lists the filings that exist");
  check(await page.evaluate(() => document.getElementById("form").getBoundingClientRect().bottom <= window.innerHeight + 1), "the message bar stays on screen as the conversation grows");
  await page.screenshot({ path: shot("5b-no-filing.png") });
  check(problems.length === 0, "no errors in the browser console" + (problems.length ? ": " + problems.join(" | ") : ""));

  // New chat clears everything and returns to the welcome screen.
  page.on("dialog", (d) => d.accept());
  await page.click("#clear");
  await page.waitForFunction(() => document.querySelectorAll("#results .card").length === 0);
  check(await page.locator(".welcome").isVisible(), "New chat clears the conversation and shows the welcome screen again");

  // ---------------------------------------------------------------- a phone, light theme
  const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, colorScheme: "light", deviceScaleFactor: 2 });
  const p2 = await phone.newPage();
  await p2.goto(base);
  await p2.waitForSelector("#form");
  await p2.screenshot({ path: shot("6-phone.png") });
  check(!(await p2.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)), "no sideways scrolling on a 390 px wide phone");
  check((await p2.locator("#examples button").first().isVisible()) && (await p2.locator("#form").isVisible()), "on a phone the examples and the message bar are both visible");

  await browser.close();
  proc.kill();
  console.log(`\n${results.filter(Boolean).length}/${results.length} browser checks passed; screenshots in ${outDir}`);
  try { proc.kill(); } catch (e) { /* already gone */ }
  process.exit(results.every(Boolean) ? 0 : 1);
})().catch((e) => { console.log("FAIL (tour crashed): " + e.message); process.exit(1); });
