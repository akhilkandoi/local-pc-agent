// web/static/md.js: a tiny markdown renderer (no libraries, works offline).
//
// Supports: **bold**, `inline code`, ``` code blocks ```, # headings,
// - bullet lists, 1. numbered lists, paragraphs and line breaks.
// Links and images are deliberately NOT supported.
//
// Safety: all text is HTML-escaped BEFORE any formatting is added, so file
// names or answers containing <script> or other tags show up as plain text.

function renderMarkdown(src) {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // Inline: `code` first, so ** inside code is left alone
  function inline(text) {
    return esc(text).split(/(`[^`]+`)/g).map((part, i) =>
      i % 2 ? "<code>" + part.slice(1, -1) + "</code>"
            : part.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    ).join("");
  }

  // Blocks: headings, lists, paragraphs
  function blocks(text) {
    const out = [];
    let list = null, para = [];
    const flushPara = () => { if (para.length) { out.push("<p>" + para.join("<br>") + "</p>"); para = []; } };
    const closeList = () => { if (list) { out.push("</" + list + ">"); list = null; } };
    const openList = (kind) => { if (list !== kind) { closeList(); out.push("<" + kind + ">"); list = kind; } };

    for (const raw of text.split("\n")) {
      const line = raw.trimEnd();
      let m;
      if (!line.trim()) { flushPara(); closeList(); }
      else if ((m = line.match(/^(#{1,4})\s+(.*)/))) {
        flushPara(); closeList();
        const n = m[1].length + 2;                    // # -> h3 ... #### -> h6
        out.push(`<h${n}>${inline(m[2])}</h${n}>`);
      }
      else if ((m = line.match(/^\s*[-*]\s+(.*)/))) { flushPara(); openList("ul"); out.push("<li>" + inline(m[1]) + "</li>"); }
      else if ((m = line.match(/^\s*\d+[.)]\s+(.*)/))) { flushPara(); openList("ol"); out.push("<li>" + inline(m[1]) + "</li>"); }
      else { closeList(); para.push(inline(line)); }
    }
    flushPara(); closeList();
    return out.join("");
  }

  // Split out ``` fenced code blocks (an unfinished one, while streaming, is fine)
  return src.split(/(```[\s\S]*?(?:```|$))/g).map((part) => {
    if (part.startsWith("```")) {
      const code = part.replace(/^```[^\n]*\n?/, "").replace(/```$/, "");
      return "<pre><code>" + esc(code) + "</code></pre>";
    }
    return blocks(part);
  }).join("");
}