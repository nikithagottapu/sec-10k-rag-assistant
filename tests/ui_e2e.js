// End-to-end test of the chat page: runs the page's real JavaScript in jsdom (a Node implementation of the
// browser's DOM) against a RUNNING server, playing the part of a user. No browser is needed.
//
//   1. start the server:   uvicorn api:app --port 8124
//   2. run this:           node tests/ui_e2e.js http://127.0.0.1:8124 [feedback-file]
//
// It makes real model calls (about two), so the server needs a working GOOGLE_API_KEY.
const { JSDOM } = require("jsdom");
const fs = require("fs");

const base = process.argv[2] || "http://127.0.0.1:8124";
const feedbackFile = process.argv[3];
const results = [];
const check = (name, ok, extra = "") => { results.push(!!ok); console.log((ok ? "PASS " : "FAIL ") + name + (extra ? `  [${extra}]` : "")); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, ms = 60000, what = "condition") {
  const end = Date.now() + ms;
  while (Date.now() < end) { try { const v = fn(); if (v) return v; } catch (e) { /* keep waiting */ } await sleep(100); }
  throw new Error("timed out waiting for " + what);
}

(async () => {
  const html = await (await fetch(base + "/")).text();
  const load = (query) => new JSDOM(html, {
    url: base + "/" + query, runScripts: "dangerously", pretendToBeVisual: true,
    beforeParse(w) {
      w.fetch = (u, o) => fetch(new URL(u, base).href, o);      // jsdom has no fetch; use Node's, with the page's relative URLs
      const D = w.HTMLDialogElement.prototype;                   // jsdom does not implement <dialog> methods
      D.showModal = function () { this.setAttribute("open", ""); };
      D.close = function () { this.removeAttribute("open"); };
      w.confirm = () => true;
      w.HTMLFormElement.prototype.requestSubmit = w.HTMLFormElement.prototype.requestSubmit ||
        function () { this.dispatchEvent(new w.Event("submit", { cancelable: true, bubbles: true })); };
    },
  });
  const dom = load("?details=1");     // the evidence view; the default view is checked further down
  const w = dom.window, d = w.document, $ = (id) => d.getElementById(id);
  const ask = async (q) => { $("question").value = q; $("form").dispatchEvent(new w.Event("submit", { cancelable: true, bubbles: true })); };

  // ---------------------------------------------------------------- start up
  // jsdom is not a real renderer: it ignores CSS priority, so it cannot say whether `hidden` wins over a rule such as
  // .row { display:flex }. That question is answered by tests/browser_tour.js in a real browser. Here we only make
  // sure the rule that makes `hidden` win is still in the stylesheet.
  check("the stylesheet makes the hidden attribute always win", /\[hidden\]\s*\{\s*display:\s*none\s*!important/.test(html));
  await waitFor(() => d.querySelectorAll("#examples button").length === 5, 20000, "the example questions");
  check("example questions are offered", d.querySelectorAll("#examples button").length === 5);
  check("the page is just the question box and the answers (no side panel, no search-method choice)", !$("filings") && !$("mode") && !d.querySelector("aside"));
  check("a one-line tip explains how to ask (company and fiscal year)", d.body.textContent.includes("name a company and a fiscal year"));
  check("the long subtitle sentence is gone", !d.body.textContent.includes("Every answer is checked against the filing, or the reply"));
  check("an empty chat shows the welcome screen, with no conversation, brand bar or New chat button yet", !$("welcome").hidden && $("column").hidden && $("brand").hidden && $("clear").hidden);
  const newest = () => { const all = d.querySelectorAll("#results .card"); return all[all.length - 1]; };   // a chat reads oldest-first, so the newest answer is last

  // ---------------------------------------------------------------- a real, answerable question
  await ask("What were Apple's total net sales in fiscal 2025?");
  const card = await waitFor(() => d.querySelector("#results .card"), 90000, "an answer card");
  check("answer card appears with the verified status", card.querySelector(".status.ok") && card.querySelector(".status").textContent === "Checked against the filing");
  check("  the answer states the figure", card.querySelector(".answer").textContent.includes("416,161"), card.querySelector(".answer").textContent.slice(0, 90));
  check("  the answer has no bracketed citation labels in the default view", !/[[A-Z]{2,5} FYd{4}/.test(card.querySelector(".answer").textContent));
  check("  supporting quotes and sources are offered, with neighbouring text tucked into its own group", card.querySelectorAll("details").length === 3 && card.querySelector("ul.sources.near"));
  check("  the list shows only the matching passages up front", card.querySelectorAll("ul.sources:not(.near) li").length >= 1 && card.querySelectorAll("ul.sources:not(.near) li").length < card.querySelectorAll("ul.sources li").length);
  check("  timing and scope badges are shown", [...card.querySelectorAll(".badge")].some((b) => /\d+ ms/.test(b.textContent)) && card.textContent.includes("AAPL"));
  check("  the question box is emptied and the send button is usable again", $("question").value === "" && $("go").disabled === false);
  check("  the question appears as a message above its answer, and the welcome screen is replaced by the thread", d.querySelector("#results .user").textContent.includes("Apple's total net sales") && $("welcome").hidden && !$("brand").hidden && !$("clear").hidden);

  // ---------------------------------------------------------------- reading the evidence
  // Open a source that matched the question (the first listed can be a neighbouring chunk, which is sometimes
  // only a page footer such as "Apple Inc. | 2025 Form 10-K | 20": short, but real).
  card.querySelector("ul.sources:not(.near) li button").click();
  await waitFor(() => $("passageMeta").textContent.includes("AAPL"), 20000, "the passage");
  check("View passage opens the dialog with the real filing text", $("passage").hasAttribute("open") && $("passageText").textContent.length > 150, `${$("passageMeta").textContent}; ${$("passageText").textContent.length} characters`);
  $("passageClose").click();
  check("  and it closes", !$("passage").hasAttribute("open"));

  // ---------------------------------------------------------------- feedback
  [...card.querySelectorAll(".fb button")].find((b) => b.textContent === "Helpful").click();
  await waitFor(() => d.querySelector("#results .card .fb").textContent.includes("Thanks"), 10000, "feedback confirmation");
  check("Helpful is sent and acknowledged", true);
  if (feedbackFile) {
    await sleep(300);
    const lines = fs.existsSync(feedbackFile) ? fs.readFileSync(feedbackFile, "utf8").trim().split("\n").map(JSON.parse) : [];
    const last = lines[lines.length - 1] || {};   // the file may already hold ratings from other runs against the same server
    check("  the rating reached the server's feedback file, tied to the request", lines.length >= 1 && last.rating === "up" && /^[0-9a-f]{12}$/.test(last.request_id), JSON.stringify(last).slice(0, 110));
  }

  // ---------------------------------------------------------------- refusals, in plain language
  await ask("What is the capital of France?");
  await waitFor(() => d.querySelectorAll("#results .card").length === 2, 60000, "the off-topic card");
  let top = newest();
  check("off-topic question -> a dashed refusal card with plain-language text and a tip", top.classList.contains("refusal") && top.textContent.includes("does not look like a question about these filings") && top.querySelector(".tip"));
  check("  no 'Checked against the filing' badge on a refusal", !top.querySelector(".status.ok"));

  await ask("What were Apple's total net sales in fiscal 2015?");
  await waitFor(() => d.querySelectorAll("#results .card").length === 3, 60000, "the no-filing card");
  top = newest();
  check("year with no filing -> says it has no such filing and lists the filings it does have", top.classList.contains("refusal") && top.textContent.includes("don't have a filing") && top.querySelector(".tip").textContent.includes("Filings I have:") && top.querySelector(".tip").textContent.includes("AAPL: FY2023"), top.querySelector(".tip").textContent.slice(0, 80));

  await ask("What is Apple's net promoter score?");
  await waitFor(() => d.querySelectorAll("#results .card").length === 4, 90000, "the unanswerable card");
  top = newest();
  check("a question the filings cannot answer -> refused, not guessed", top.classList.contains("refusal") && !top.querySelector(".status.ok"), top.textContent.slice(top.textContent.indexOf("No answer given"), top.textContent.indexOf("No answer given") + 90));

  // ---------------------------------------------------------------- history
  const stored = JSON.parse(w.localStorage.getItem("filing-qa-chat"));
  check("history is saved in the browser (oldest first, like a chat)", stored.length === 4 && stored[0].question.includes("fiscal 2025") && stored[3].question.includes("net promoter"));
  const users = [...d.querySelectorAll("#results .user")].map((u) => u.textContent);
  check("the thread shows the questions in the order they were asked", users.length === 4 && users[0].includes("Apple's total net sales in fiscal 2025") && users[3].includes("net promoter"));
  $("clear").click();
  check("New chat empties the thread and the saved copy and brings back the welcome screen", d.querySelectorAll("#results .card").length === 0 && JSON.parse(w.localStorage.getItem("filing-qa-chat")).length === 0 && !$("welcome").hidden);

  // ---------------------------------------------------------------- safety: a hostile answer must not run
  const [hostileUser, hostile] = w.renderTurn({
    question: "<img src=x onerror=alert(1)>", answer: "<script>window.__pwned = 1</script> see [AAPL FY2025 Item 7] <b>bold</b>", refused: false,
    quotes: ["<img src=y onerror=alert(2)>"], sources: [], scope: { companies: ["<i>x</i>"], description: "<u>d</u>" }, elapsed_ms: 1, feedback: null,
  });
  d.body.append(hostileUser, hostile);
  check("hostile model output is shown as text: no script, image, bold or italic element is created",
    !hostile.querySelector("script, img, b, i, u") && hostile.textContent.includes("<script>") && w.__pwned === undefined);
  check("  the same holds for a hostile question in the user's own message", !hostileUser.querySelector("img, script") && hostileUser.textContent.includes("<img"));
  check("  the citation inside it is still turned into a tag", hostile.querySelectorAll(".cite").length === 1);

  // ---------------------------------------------------------------- the default view hides the internals
  const plainWin = load("").window;
  const [, plainCard] = plainWin.renderTurn({
    question: "q", answer: "Apple reported $416,161 million [AAPL FY2025 Item 7 Results].", refused: false,
    quotes: ["a verbatim quote"], sources: [{ id: "x", ticker: "AAPL", form: "10-K", fiscal_year: 2025, section: "Item 7", matched: true }],
    scope: { companies: ["AAPL"], description: "AAPL FY2025" }, elapsed_ms: 123, cached: true, feedback: null,
  });
  check("by default no badge, supporting text, sources or timing is shown", !plainCard.querySelector(".status, details, .badge, blockquote, ul.sources") && !plainCard.textContent.includes("123 ms"));
  check("  the answer is plain prose without citation labels", plainCard.querySelector(".answer").textContent === "Apple reported $416,161 million." && !plainCard.querySelector(".cite"));
  check("  the Helpful / Not helpful buttons remain", plainCard.querySelectorAll(".fb button").length === 2);

  // ---------------------------------------------------------------- errors the user can act on
  const realFetch = w.fetch;
  w.fetch = async (u) => (String(u).includes("/ask")
    ? new Response(JSON.stringify({ detail: "Too many requests" }), { status: 429, headers: { "Retry-After": "3" } })  // Node's Response: jsdom has none
    : realFetch(u));
  await ask("Another question please");
  await waitFor(() => /try again in \d+ second/.test($("status").textContent), 5000, "the countdown");
  check("a 429 shows a countdown instead of an error", /You are asking too quickly\. You can try again in \d+ second/.test($("status").textContent), $("status").textContent);
  w.fetch = async (u) => (String(u).includes("/ask") ? new Response("{}", { status: 401 }) : realFetch(u));
  await waitFor(() => !$("go").disabled, 5000);
  await ask("Another question please");
  await waitFor(() => !$("keyrow").hidden, 5000, "the API key box");
  check("a 401 reveals the API-key box and explains", !$("keyrow").hidden && d.querySelector("#results .error").textContent.includes("API key"));
  w.fetch = async () => { throw new TypeError("network down"); };
  await waitFor(() => !$("go").disabled, 5000);
  await ask("Another question please");
  await waitFor(() => [...d.querySelectorAll("#results .error")].some((e) => e.textContent.includes("Could not reach the server")), 5000, "the network error");
  await waitFor(() => !$("go").disabled, 5000, "the button to re-enable");
  check("a network failure gives a clear message and re-enables the button", true);

  console.log(`\n${results.filter(Boolean).length}/${results.length} UI checks passed`);
  process.exit(results.every(Boolean) ? 0 : 1);
})().catch((e) => { console.log("FAIL (test crashed): " + e.message); process.exit(1); });
