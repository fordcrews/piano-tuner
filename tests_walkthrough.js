// Checks the guided-tuning sequence in index.html.
const fs = require('fs');
const html = fs.readFileSync(__dirname + '/index.html', 'utf8');
const core = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)][0][1];
const PT = new Function(core + '\nreturn PT;')();
const N = m => PT.noteName(m, true);
let fails = 0;
const ok = (c, msg) => { console.log((c ? 'PASS ' : 'FAIL ') + msg); if (!c) fails++; };

const steps = PT.buildWalkthrough();
const tuning = steps.filter(s => s.strings !== 'unison');
const keys = tuning.map(s => s.midi);
const uniq = new Set(keys);
ok(keys.length === 88, 'pass 1 has 88 key-tuning steps (got ' + keys.length + ')');
ok(uniq.size === 88, 'every key appears exactly once as a tuning step (unique ' + uniq.size + ')');
ok([...Array(88).keys()].every(i => uniq.has(21 + i)), 'covers A0..C8 with no gaps');

// order
ok(steps[0].midi === 69 && steps[0].stage === 'pitch', 'starts with A4 pitch');
const temp = steps.filter(s => s.stage === 'temperament').map(s => s.midi);
ok(JSON.stringify(temp) === JSON.stringify([57,64,59,54,61,56,63,58,65,53,60,55,62]), 'temperament order ' + temp.map(N).join(' '));
ok(new Set([...temp, 69]).size === 14 && temp.every(m => m >= 53 && m <= 65), 'temperament covers F3..F4 plus A4');
// each temperament step is a 4th, 5th or octave from an already tuned note
const tuned = new Set([69]);
let relOk = true;
for (const s of steps.filter(s => s.stage === 'temperament')) {
  const d = Math.abs(s.midi - s.ref);
  if (!tuned.has(s.ref) || ![5, 7, 12].includes(d)) relOk = false;
  tuned.add(s.midi);
}
ok(relOk, 'each temperament note is tuned as a 4th/5th/octave from a note already set');
const stages = steps.map(s => s.stage);
const order = ['pitch', 'temperament', 'temp-unison', 'treble', 'bass'];
ok(stages.every((s, i) => i === 0 || order.indexOf(s) >= order.indexOf(stages[i-1])), 'stages run pitch -> temperament -> unisons -> treble -> bass');
const uni = steps.filter(s => s.stage === 'temp-unison').map(s => s.midi);
ok(uni.every(m => PT.stringCount(m) > 1) && uni.length === 14, 'unison steps for the 14 temperament notes (' + uni.length + ')');
const treb = steps.filter(s => s.stage === 'treble').map(s => s.midi);
ok(treb.every((m, i) => i === 0 || m > treb[i-1]) && treb[0] === 66 && treb[treb.length-1] === 108 && !treb.includes(69), 'treble ascends F#4..C8 (' + treb.length + ' keys)');
ok(steps.filter(s => s.stage === 'treble').every(s => s.ref === s.midi - 12), 'treble notes tuned as octaves above');
const bass = steps.filter(s => s.stage === 'bass').map(s => s.midi);
ok(bass.every((m, i) => i === 0 || m < bass[i-1]) && bass[0] === 52 && bass[bass.length-1] === 21, 'bass descends E3..A0 (' + bass.length + ' keys)');
ok(steps.filter(s => s.stage === 'bass').every(s => s.ref === s.midi + 12), 'bass notes tuned as octaves below');

// check pass
const c0 = PT.buildCheckPass([], []);
ok(JSON.stringify(c0.slice(0, 14).map(s => s.midi)) === JSON.stringify([69, ...PT.WALK_TEMP_KEYS]), 'check pass starts with A4 and the temperament');
const c1 = PT.buildCheckPass([40, 90], [30]);
const cm = c1.map(s => s.midi);
ok([39,40,41,89,90,91,29,30,31].every(m => cm.includes(m)), 'check pass adds far-off/skipped notes and their neighbours');
ok(new Set(cm).size === cm.length, 'check pass has no duplicate keys');
ok(c1.every(s => s.check), 'check pass steps are marked as checks');
console.log('pass 1 steps total (incl. unisons):', steps.length, '| check pass default:', c0.length, c0.map(s => N(s.midi)).join(' '));
console.log(fails ? 'RESULT: FAIL (' + fails + ')' : 'RESULT: PASS');
process.exit(fails ? 1 : 0);
