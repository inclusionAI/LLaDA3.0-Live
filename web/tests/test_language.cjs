// Use the real translation module with a minimal document and preference store.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(
    path.join(__dirname, "../static/i18n.js"),
    "utf8",
);
const html = fs.readFileSync(path.join(__dirname, "../index.html"), "utf8");
assert.doesNotMatch(html, /id="chunk"|200 ms/);
assert.match(html, /<details class="advanced" id="promptEditor">/);

const preferences = new Map();
function page(language) {
    const select = {};
    const label = { data: " 开始通话 ", isConnected: true };
    const ctx = vm.createContext({
        NodeFilter: { SHOW_TEXT: 4 },
        navigator: { languages: [language] },
        window: {
            addEventListener(type, fn) {
                this[type] = fn;
            },
        },
        document: {
            getElementById: () => select,
            documentElement: {},
            createTreeWalker() {
                const nodes = [label];
                return { nextNode: () => nodes.shift() };
            },
            querySelectorAll: () => [],
        },
        localStorage: {
            getItem: (key) => preferences.get(key),
            setItem: (key, value) => preferences.set(key, value),
            removeItem: (key) => preferences.delete(key),
        },
    });
    vm.runInContext(source.replace(/^export /gm, ""), ctx);
    ctx.initLanguage(() => {});
    return { ctx, select, label };
}
const { ctx, select, label } = page("zh-TW");
assert.equal(label.data, "开始通话");
ctx.navigator.languages = ["fr-FR"];
ctx.window.languagechange();
assert.equal(label.data, "Start call");
select.value = "zh";
select.onchange();
assert.equal(page("en-US").label.data, "开始通话");
select.value = "auto";
select.onchange();
assert.equal(page("en-US").label.data, "Start call");
assert.equal(ctx.tr("倾听中"), "Listening");
assert.equal(ctx.tr("custom"), "custom");
console.log("LANGUAGE_PASS");
