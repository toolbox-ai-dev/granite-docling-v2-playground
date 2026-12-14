// Editing a finished conversion, in the playground's deployment of the viewer (viewer_pin.py appends this to config.js).
//
// The viewer edits files it opened (`markup`, `archive`); a document the host `show`s is a `live` entry it only
// displays. Once such a document is complete, this lets it be edited as well, in the Raw source, in the visual
// inspector and with undo/redo, and tells the host about every edit (`doclang-viewer:edited`), which keeps its
// downloads in step (see `on_edit` in app.py). Save keeps the state as it is in memory (Discard goes back to it).
// The Raw source is shown in colour, as the formatted DocLang is.
//
// It leans on the viewer's own functions and variables by name, so it belongs to the pinned commit: check it again
// when VIEWER_COMMIT moves. When a name is gone, it does nothing and says so in the console.
document.addEventListener("DOMContentLoaded", () => {
  highlightRawView();

  // The DocLang pane's views in the order Visual, Raw, Tokens (the viewer's own is Raw, Visual, Tokens).
  const rawButton = document.getElementById("btn-view-raw");
  const visualButton = document.getElementById("btn-view-visual");
  if (rawButton && visualButton && rawButton.nextElementSibling === visualButton) rawButton.before(visualButton);

  const needed = [
    "editableEntry", "commitMarkupText", "applyLiveDocument", "rebuildDocumentInPlace", "switchToFile",
    "revertActiveFile", "applyEdit", "flushPendingEdit", "downloadCatalogFile", "selectElement", "syncEditUi",
    "showFormattedMarkup",
  ];
  if (!needed.every((name) => typeof window[name] === "function")) {
    console.warn("[playground] the viewer has changed: its conversions cannot be edited");
    return;
  }

  const baseEditableEntry = window.editableEntry;
  const baseCommitMarkupText = window.commitMarkupText;
  const baseApplyLiveDocument = window.applyLiveDocument;

  const activeLive = () => {
    const entry = fileCatalog[activeFileIndex];
    return entry?.kind === "live" ? entry : null;
  };
  const tell = (markup) => {
    hostLink?.window.postMessage({ type: "doclang-viewer:edited", markup }, hostLink.origin);
  };

  // A live document is editable once it is complete and well-formed (while it is written, it is not).
  window.editableEntry = () => {
    const entry = baseEditableEntry();
    if (entry) return entry;
    const live = activeLive();
    const source = live?.source;
    return editingOn && state && live && !live.playing && source.complete && !source.malformed ? live : null;
  };

  // The viewer's own commit writes file bytes into the entry's source; a live entry's source is its markup, with
  // the page images, so the edited text goes in there. What the host's tokenizer said is no longer true of it.
  window.commitMarkupText = async (text, { record = true, reselect = null } = {}) => {
    const entry = activeLive();
    if (!entry || entry !== window.editableEntry()) return baseCommitMarkupText(text, { record, reselect });
    const previousText = state.markupXml;
    const previous = entry.source;
    entry.source = { ...previous, markupXml: text, writtenXml: text, tokens: null };
    if (!entry.dirty) {
      entry.savedSource = previous;
      entry.savedText = previousText;
    }
    entry.dirty = text !== entry.savedText;
    if (!entry.dirty) entry.savedSource = null;
    if (!markupEditor) entry.validation = null;
    const facet = selectedFacet;
    if (record) {
      (entry.undoStack ??= []).push(previousText);
      entry.redoStack = [];
    }
    if (markupEditor) rebuildDocumentInPlace(entry, text);
    else await switchToFile(activeFileIndex);
    if (state) state.sharedPageUrls = true; // the page images are the entry's, kept from one version to the next
    if (reselect && state?.idToElement?.has(reselect)) selectElement(reselect, facet);
    tell(text);
    return true;
  };

  // A document the host shows again (a new conversion) starts over: nothing of the edits is left to save or undo.
  // A conversion that starts opens in the Visual view, whichever view was left on (the viewer would otherwise keep
  // the Raw or Tokens one); the user can switch while it is written, and the next chunks leave that choice alone.
  window.applyLiveDocument = async (doc) => {
    const entry = fileCatalog.find((e) => e.kind === "live" && e.label === doc.name);
    const starting = !doc.complete && (!entry || entry.source?.complete !== false);
    if (entry) Object.assign(entry, { dirty: false, savedSource: null, savedText: null, undoStack: [], redoStack: [] });
    const result = await baseApplyLiveDocument(doc);
    if (starting) await window.showFormattedMarkup(false);
    return result;
  };

  // Save and Discard of a live document. There is no file to write: every edit is the host's document already (see
  // `tell`), so Save only keeps this state as the one Discard goes back to, in memory. Discard goes back to the last
  // saved state (the model's output, before one) and tells the host. Before the viewer's own handlers, which would
  // write the entry's source as if it were file bytes.
  const saveButton = document.getElementById("btn-save");
  if (saveButton) saveButton.title = "Keep the changes: Discard goes back to this version";
  document.addEventListener("click", async (event) => {
    const button = event.target.closest?.("#btn-save, #btn-revert");
    const entry = activeLive();
    if (!button || !entry || entry !== window.editableEntry()) return;
    event.stopImmediatePropagation();
    if (button.id === "btn-save") {
      await flushPendingEdit();
      if (markupEditor && !(await applyEdit({ stay: true }))) return;
      entry.dirty = false;
      entry.savedSource = null; // the next edit takes what is saved now as the version to go back to
      syncEditUi();
      window.showFileNote?.("Saved. Discard now goes back to this version.");
    } else {
      const before = state.markupXml;
      await revertActiveFile();
      if (state && state.markupXml !== before) tell(state.markupXml);
    }
  }, true);
});

// The Raw view is a textarea over a copy of its text (the viewer's "backdrop", which carries the current line, the
// selected element and the caret). Here the textarea's own text is made invisible and the copy drawn in colours, in
// those of the formatted DocLang: the two are the same text in the same place, so the caret and the selection stay
// where they are. If the viewer no longer has the function that draws the copy, the text stays plain.
function highlightRawView() {
  if (typeof window.appendEditorBackdropText !== "function") {
    console.warn("[playground] the viewer has changed: its Raw view is not coloured");
    return;
  }
  const style = document.createElement("style");
  style.textContent = `
    .hl-raw .markup-editor:not([readonly]) { color: transparent; caret-color: var(--text); }
    .hl-raw .markup-editor[readonly] { color: transparent; }
    .hl-raw .markup-editor::selection { background: color-mix(in srgb, var(--accent) 35%, transparent); color: transparent; }
    .hl-raw .markup-editor-backdrop { color: var(--xml-text); }
    .hl-tag { color: var(--xml-tag); }
    .hl-bracket { color: var(--xml-bracket); }
    .hl-attr-name { color: var(--xml-attr-name); }
    .hl-attr-value { color: var(--xml-attr-value); }
    .hl-cdata { color: var(--xml-cdata); }
    .hl-delimiter, .hl-comment { color: var(--xml-cdata-delimiter); }
  `;
  document.head.appendChild(style);
  document.documentElement.classList.add("hl-raw");

  // CDATA, a comment, a processing instruction, or a tag. What is cut off at the end (a draft, or a document still
  // written) is read as far as it goes; a "<" that starts none of them is text.
  const PIECE = /<!\[CDATA\[[\s\S]*?(?:\]\]>|$)|<!--[\s\S]*?(?:-->|$)|<\?[\s\S]*?(?:\?>|$)|<(\/?)([^\s/>!?<]+)((?:"[^"]*"|'[^']*'|[^>"'<])*)(>|$)/g;
  const ATTRIBUTE_PART = /(\s+)|([^\s=/"']+)|(=)|("[^"]*"|'[^']*')|([\s\S])/g;
  const ATTRIBUTE_CLASS = [null, "", "hl-attr-name", "hl-bracket", "hl-attr-value", "hl-bracket"];

  let cached = { value: null, ranges: null };
  /** `[start, end, class]` for the whole text, in order; kept for the next call, as it is drawn again at each caret move. */
  const rangesOf = (value) => {
    if (cached.value === value) return cached.ranges;
    const ranges = [];
    const add = (start, end, cls) => {
      if (end <= start) return;
      const last = ranges[ranges.length - 1];
      if (last && last[2] === cls && last[1] === start) last[1] = end;
      else ranges.push([start, end, cls]);
    };
    let at = 0;
    for (const match of value.matchAll(PIECE)) {
      const start = match.index;
      const end = start + match[0].length;
      add(at, start, "");
      if (match[0].startsWith("<![CDATA[")) {
        const close = match[0].endsWith("]]>") ? 3 : 0;
        add(start, start + 9, "hl-delimiter");
        add(start + 9, end - close, "hl-cdata");
        add(end - close, end, "hl-delimiter");
      } else if (match[2] === undefined) {
        add(start, end, "hl-comment");
      } else {
        let pos = start;
        const next = (length, cls) => {
          add(pos, pos + length, cls);
          pos += length;
        };
        next(match[1] ? 2 : 1, "hl-bracket");
        next(match[2].length, "hl-tag");
        for (const part of match[3].matchAll(ATTRIBUTE_PART)) {
          next(part[0].length, ATTRIBUTE_CLASS[part.findIndex((group, i) => i > 0 && group !== undefined)]);
        }
        next(end - pos, "hl-bracket");
      }
      at = end;
    }
    add(at, value.length, "");
    cached = { value, ranges };
    return ranges;
  };

  /** Appends [from, to) of `value` to `parent`, in colour. */
  const appendHighlighted = (parent, value, from, to) => {
    const ranges = rangesOf(value);
    let low = 0;
    let high = ranges.length;
    while (low < high) {
      const mid = (low + high) >> 1;
      if (ranges[mid][1] <= from) low = mid + 1;
      else high = mid;
    }
    for (let i = low; i < ranges.length && ranges[i][0] < to; i += 1) {
      const [start, end, cls] = ranges[i];
      const text = value.slice(Math.max(start, from), Math.min(end, to));
      if (!cls) {
        parent.append(text);
        continue;
      }
      const span = document.createElement("span");
      span.className = cls;
      span.textContent = text;
      parent.append(span);
    }
  };

  // As the viewer's own (same cuts, same marks), with the text in colour.
  window.appendEditorBackdropText = (parent, value, from, to, element, caret = -1) => {
    const inside = (at) => Math.min(Math.max(at, from), to);
    const cuts = [from, to];
    if (element) cuts.push(inside(element.start), inside(element.end));
    if (caret >= 0) cuts.push(caret);
    const points = [...new Set(cuts)].sort((x, y) => x - y);
    const addCaret = (at) => {
      if (at !== caret) return;
      const mark = document.createElement("span");
      mark.className = "markup-editor-caret";
      parent.append(mark);
    };
    for (let i = 0; i < points.length - 1; i += 1) {
      addCaret(points[i]);
      if (element && points[i] >= element.start && points[i + 1] <= element.end) {
        const mark = document.createElement("span");
        mark.className = "markup-editor-element";
        appendHighlighted(mark, value, points[i], points[i + 1]);
        parent.append(mark);
      } else {
        appendHighlighted(parent, value, points[i], points[i + 1]);
      }
    }
    addCaret(points[points.length - 1]);
  };
}
