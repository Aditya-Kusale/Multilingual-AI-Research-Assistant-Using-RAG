const examples = {
  en: "What recall at ten did hybrid retrieval reach overall?",
  fr: "Quel est l'effet du fil d'Ariane sur la précision des citations ?",
  hi: "पुनर्क्रमण से शुद्धता में कितना सुधार हुआ?",
  zh: "为什么空格切分在中文语料上失效？"
};
const glyph = {en:"Aa",fr:"É",hi:"अ",zh:"文"};

function create(root, data) {
  const $ = selector => root.querySelector(selector);
  const el = (tag, text, css = "") => {
    const node = document.createElement(tag);
    node.className = css;
    node.textContent = text;
    return node;
  };
  const language = code => data.languages[code] || code;
  root.innerHTML = `
    <header><div class="wrap">
      <strong><svg viewBox="0 0 40 40" width="35" height="35" aria-hidden="true">
      <rect width="40" height="40" rx="11" fill="#165347"/>
      <g fill="none" stroke="#fdf9ee" stroke-width="1.7">
      <circle cx="20" cy="20" r="13"/><ellipse cx="20" cy="20" rx="6" ry="13"/>
      <path d="M7 20H33M10 12Q20 17 30 12M10 28Q20 23 30 28"/></g></svg>Polyglot</strong>
      <button class="library-link">Source library ↓</button>
    </div></header>
    <div class="wrap" role="region" aria-label="Research workspace">
      <section class="hero">
        <div class="intro">
          <small>Multilingual research</small>
          <h1>One question.<br><em>Four languages.</em></h1>
          <p>Explore research in English, French, Hindi and Chinese. Follow each citation to the original passage.</p>
        </div>
      </section>
      <form class="card">
        <label for="question">Research question</label>
        <textarea id="question" maxlength="2000" rows="2" dir="auto" required placeholder="What would you like to find in the papers?"></textarea>
        <div class="controls">
          <label id="answerLang">Answer language<select id="lang"><option value="auto">Match question</option></select></label>
          <label>Passages<select id="limit"><option>3</option><option selected>6</option><option>9</option><option>12</option></select></label>
          <button class="primary" type="submit">Search papers <span aria-hidden="true">→</span></button>
        </div>
        <p class="mode"></p>
      </form>
      <div class="examples"><b>Try a question</b></div>
      <p role="status" id="status" tabindex="-1"></p>
      <section id="result" tabindex="-1" hidden></section>
      <section id="library" tabindex="-1"><h2>Source library</h2><div class="books"></div></section>
      <footer>Polyglot · Sample research collection
        <a href="https://github.com/Aditya-Kusale/Multilingual-AI-Research-Assistant-Using-RAG" target="_blank" rel="noopener noreferrer">View on GitHub</a>
      </footer>
    </div>`;
  const art = root.parentNode.querySelector("template");
  if (art) $(".hero").append(art.content.cloneNode(true));
  const question = $("#question");
  const output = $("#result");
  const status = $("#status");
  const move = node => {
    node.focus({preventScroll:true});
    node.scrollIntoView({block:"start"});
  };
  $(".library-link").onclick = () => move($("#library"));
  $("#answerLang").hidden = data.extracts;
  if (!data.extracts) {
    for (const [code,name] of Object.entries(data.languages)) $("#lang").add(new Option(name,code));
  }
  $(".mode").textContent = (data.extracts
    ? "Source extracts · Passages stay in their original language."
    : "Generated answers · Your question and passages are sent to " + data.provider + ".") +
    (data.backend === "hashing" ? " Offline search works best with words from the source." : "");
  for (const [code, example] of Object.entries(examples)) {
    const chip = el("button",language(code));
    chip.onclick = () => { question.value = example; question.focus(); };
    $(".examples").append(chip);
  }
  let pending = false;
  function busy(value) {
    pending = value;
    root.querySelectorAll("button, textarea, select").forEach(node => node.disabled = value);
    output.setAttribute("aria-busy",String(value));
  }
  let returnFocus = question;
  function request(payload, opener = question) {
    if (pending) return;
    returnFocus = opener;
    // A new request invalidates both the old evidence and its download.
    output.hidden = true;
    output.replaceChildren();
    busy(true);
    status.textContent = payload.document ? "Opening source…" : "Searching the collection…";
    status.focus();
    root.trigger("request",payload);
  }
  $("form").onsubmit = event => {
    event.preventDefault();
    if (!question.value.trim()) {
      status.textContent = "Enter a question or choose an example.";
      question.focus();
      return;
    }
    request({question:question.value.trim(), language:$("#lang").value, limit:Number($("#limit").value)});
  };
  for (const doc of data.documents) {
    const book = el("button","", "book card");
    const symbol = el("span",glyph[doc.language] || doc.language,"glyph " + doc.language);
    symbol.setAttribute("aria-hidden","true");
    const title = el("b",doc.title);
    title.lang = doc.language;
    book.append(symbol,el("small",language(doc.language)),title,
      el("span",doc.count + (doc.count === 1 ? " passage" : " passages")));
    book.onclick = () => request({document:doc.id}, book);
    $(".books").append(book);
  }
  function show(response) {
    busy(false);
    status.textContent = "";
    if (response.error && returnFocus === question) {
      status.textContent = response.error;
      question.focus();
      return;
    }
    output.replaceChildren();
    output.hidden = false;
    const result = response.result;
    const items = result ? result.contexts : (response.passages || []);
    const heading = el("div","","heading");
    const close = el("button","Close");
    const opener = returnFocus;
    close.onclick = () => { output.hidden = true; opener.focus(); };
    const title = el("h2",result ? "Search results" : items[0]?.title || "Source");
    if (!result && items[0]?.title && items[0].language) title.lang = items[0].language;
    heading.append(title,close);
    output.append(heading);
    let warning = "";
    if (!result && !items.length) {
      output.append(el("p",response.error || "No passages are available for this source.","warning"));
    }
    const answerText = !data.extracts && result ? result.answer?.trim() : "";
    if (result) {
      const query = el("p",result.question,"query");
      if (result.questionLanguage) query.lang = result.questionLanguage;
      query.dir = "auto";
      output.append(query);
      if (!items.length) {
        const hint = data.backend === "hashing"
          ? "Offline search cannot translate queries. Try keywords in the source language."
          : "Try a term from the source library.";
        warning = "No matching passages. " + hint;
      } else if (!data.extracts && !answerText) {
        warning = "No answer was generated. Review the retrieved passages below.";
      } else if (result.unsupported) {
        warning = "The sources may not support an answer. Check the passages before drawing conclusions.";
      }
      if (warning) output.append(el("p",warning,"warning"));
      if (answerText && items.length) {
        const answer = el("div","","answer");
        if (result.answerLanguage) answer.lang = result.answerLanguage;
        answer.dir = "auto";
        for (const part of answerText.split(/(\[C\d+\])/g)) {
          const marker = items.find(item => item.marker && part === "[" + item.marker + "]");
          if (!marker) { answer.append(part); continue; }
          const cite = el("button",part,"cite");
          cite.onclick = () => {
            const target = $("#source-" + marker.marker);
            target.open = true;
            move(target.querySelector("summary"));
          };
          answer.append(cite);
        }
        output.append(answer);
      }
    }
    items.forEach((item,i) => {
      const section = el("details","");
      const marker = "C" + (i+1);
      section.id = "source-" + marker;
      section.open = i === 0;
      const label = item.section && item.section !== item.title ? " · " + item.section : "";
      const summary = el("summary",(result ? "[" + marker + "] " : "") + (result ? item.title + label : item.section || item.title));
      summary.lang = item.language;
      const body = el("p",item.text);
      body.lang = item.language;
      body.dir = "auto";
      section.append(summary,body,el("small",language(item.language) + " · " + item.file));
      if (result) section.append(el("p", "Dense rank " + (item.dense ?? "—") + " · BM25 rank " + (item.sparse ?? "—") + " · Score " + item.score + (item.rerank == null ? "" : " · Rerank " + item.rerank),"ranks"));
      output.append(section);
    });
    if (items.length) {
      const download = el("button","Download notes");
      download.onclick = () => {
        const notes = [result?.question, warning, answerText,
          ...items.map((p,i) => {
            const source = [p.title, p.section !== p.title && p.section, p.file].filter(Boolean).join(" · ");
            return `[C${i+1}] ${source}\n${p.text}`;
          })];
        const a = document.createElement("a");
        a.href = URL.createObjectURL(new Blob([notes.filter(Boolean).join("\n\n")],{type:"text/plain;charset=utf-8"}));
        a.download = "polyglot-notes.txt";
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href),2000);
      };
      output.append(download);
    }
    move(output);
  }
  return show;
}

export default function({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector("#workspace");
  root.trigger = setTriggerValue;
  root.show ??= create(root,data);
  if (data.response && root.last !== data.response.id) {
    root.last = data.response.id;
    root.show(data.response);
  }
}
