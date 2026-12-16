// Runs the page's own network code on every embedded frame and writes the probabilities for comparison with PyTorch.
const fs = require('fs'), Y = require('./net.js'), D = JSON.parse(fs.readFileSync('data.json'));
const nets = {}; for (const k in D.nets) nets[k] = D.nets[k].map(Y.load);
const out = {};
for (const r of D.recs) {
  const fr = Buffer.from(r.frames, 'base64'); const P = new Float32Array(r.n * 3); const t0 = process.hrtime.bigint();
  for (let i = 0; i < r.n; i++) { const p = Y.vote(nets[r.nets], fr.subarray(i * 768, i * 768 + 768)); P.set(p, i * 3); }
  console.log('rec', r.rec, 'frames', r.n, 'ms per frame (3 nets)', (Number(process.hrtime.bigint() - t0) / 1e6 / r.n).toFixed(2));
  fs.writeFileSync('js_' + r.rec + '.f32', Buffer.from(P.buffer));
}
