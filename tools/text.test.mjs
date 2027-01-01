// The words of the game: nothing missing in either language, no key that is never used, and no Vietnamese outside src/text.js. Run: npm test
import { execFileSync } from 'node:child_process'; import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { TEXT } from '../src/text.js';
let bad = 0; const ok = (name, wrong) => { console.log(wrong.length ? 'FAIL' : 'ok  ', name, wrong.join(', ')); if (wrong.length) bad++; }, at = (f) => new URL('../' + f, import.meta.url), read = (f) => readFileSync(at(f), 'utf8');
const keys = Object.keys(TEXT), holes = (s) => (s.match(/\{\w+\}/g) ?? []).sort().join();
ok(`all ${keys.length} texts are there in both languages`, keys.filter((k) => TEXT[k].length !== 2 || !TEXT[k].every((s) => s.trim())));
ok('with the same {values}', keys.filter((k) => holes(TEXT[k][0]) !== holes(TEXT[k][1])));
ok('the English has no Vietnamese in it', keys.filter((k) => k !== 'name' && marked(TEXT[k][0])));
// what the code asks for: say('key'), data-say="key", data-label="key", and the lists in hud.js, where every entry also needs its key_
const code = readdirSync(at('src')).filter((f) => f.endsWith('.js') && f !== 'text.js').map((f) => read('src/' + f)).join('\n'), words = new Set(code.match(/[\w-]+/g)), hud = read('src/hud.js');
const list = (name) => [...hud.match(new RegExp(`\\b${name} = ([[{][^;]*?[\\]}])(?:;|, [A-Z]+ =)`))[1].matchAll(/'([\w-]+)'/g)].map((m) => m[1]), pairs = ['LOG', 'HOW', 'MORE'].flatMap(list);
const asked = [...code.matchAll(/(?:(?<![.\w])say\(|data-say="|data-label=")'?([a-z][\w-]*)['"]/g)].map((m) => m[1]).concat(pairs, pairs.map((k) => k + '_'), list('TIME'));
ok(`every key the code asks for exists (${asked.length} places)`, asked.length > 120 ? asked.filter((k) => !TEXT[k]) : ['found too few']);
ok('and none is left over', keys.filter((k) => !words.has(k) && !words.has(k.replace(/_$/, ''))));
/** Letters with Vietnamese marks (or marks of their own), apart from the name of the game and the signs for times and divided by */
function marked(s) { return /[\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u0300-\u036f\u1e00-\u1eff]/.test(s.replace(/xanh thẳm/gi, '')); }
const files = existsSync(at('.git')) ? execFileSync('git', ['ls-files', '-z'], { cwd: at('.'), encoding: 'utf8' }).split('\0').filter((f) => f && f !== 'src/text.js' && existsSync(at(f))) : [];
ok(`no Vietnamese in the other ${files.length} files`, files.filter((f) => marked(f) || (/\.(js|mjs|py|swift|html|css|md|json|yml|txt)$/.test(f) && marked(read(f)))));
process.exit(bad ? 1 : 0);
