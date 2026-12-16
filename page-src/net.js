// The posture network, written out in plain JavaScript. Same layers and numbers as the trained PyTorch net:
// conv 1>12, conv 12>24, 2x2 max pool, conv 24>24, global max + global mean, linear 48>3, softmax.
var YNet = (function () {
  function b64f32(s) { var b = atob(s), u = new Uint8Array(b.length); for (var i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); }
  function load(s) {
    var f = b64f32(s), o = 0; function take(n) { var a = Float64Array.from(f.subarray(o, o + n)); o += n; return a; }
    return { w1: take(108), b1: take(12), w2: take(2592), b2: take(24), w3: take(5184), b3: take(24), wf: take(144), bf: take(3) };
  }
  // 3x3 convolution with zero padding 1, then ReLU. x: [cin, n, n] flat, returns [cout, n, n] flat.
  // The input is first copied into a frame with a one-pixel border of zeros, so the inner loop has no edge cases.
  var PAD = new Float64Array(24 * 34 * 34);
  function conv(x, n, cin, cout, w, b, out) {
    var nn = n * n, m = n + 2, mm = m * m;
    PAD.fill(0, 0, cin * mm);
    for (var ci = 0; ci < cin; ci++) for (var y = 0; y < n; y++) { var pb = ci * mm + (y + 1) * m + 1, xb = ci * nn + y * n; for (var xx = 0; xx < n; xx++) PAD[pb + xx] = x[xb + xx]; }
    for (var co = 0; co < cout; co++) {
      var ob = co * nn, bias = b[co];
      for (var i = 0; i < nn; i++) out[ob + i] = bias;
      for (var c = 0; c < cin; c++) {
        var wb = (co * cin + c) * 9, w0 = w[wb], w1 = w[wb + 1], w2 = w[wb + 2], w3 = w[wb + 3], w4 = w[wb + 4], w5 = w[wb + 5], w6 = w[wb + 6], w7 = w[wb + 7], w8 = w[wb + 8], cb = c * mm;
        for (var yy = 0; yy < n; yy++) {
          var r0 = cb + yy * m, r1 = r0 + m, r2 = r1 + m, o = ob + yy * n;
          for (var q = 0; q < n; q++) out[o + q] += w0 * PAD[r0 + q] + w1 * PAD[r0 + q + 1] + w2 * PAD[r0 + q + 2] + w3 * PAD[r1 + q] + w4 * PAD[r1 + q + 1] + w5 * PAD[r1 + q + 2] + w6 * PAD[r2 + q] + w7 * PAD[r2 + q + 1] + w8 * PAD[r2 + q + 2];
        }
      }
      for (var j = 0; j < nn; j++) if (out[ob + j] < 0) out[ob + j] = 0;
    }
    return out;
  }
  var X = new Float64Array(1024), A1 = new Float64Array(12 * 1024), A2 = new Float64Array(24 * 1024), PL = new Float64Array(24 * 256), A3 = new Float64Array(24 * 256), FT = new Float64Array(48);
  // frame: 768 bytes, 0..255 standing for -2..+12 degrees above the empty room. Returns [upright, sitting, lying].
  function run(net, frame) {
    X.fill(0);
    for (var i = 0; i < 768; i++) X[128 + i] = (frame[i] / 255 * 14 - 2) / 5;     // 24 rows placed in the middle of 32
    conv(X, 32, 1, 12, net.w1, net.b1, A1); conv(A1, 32, 12, 24, net.w2, net.b2, A2);
    for (var c = 0; c < 24; c++) for (var y = 0; y < 16; y++) for (var x = 0; x < 16; x++) {
      var p = c * 1024 + y * 64 + x * 2, m = A2[p]; if (A2[p + 1] > m) m = A2[p + 1]; if (A2[p + 32] > m) m = A2[p + 32]; if (A2[p + 33] > m) m = A2[p + 33]; PL[c * 256 + y * 16 + x] = m;
    }
    conv(PL, 16, 24, 24, net.w3, net.b3, A3);
    for (var c2 = 0; c2 < 24; c2++) { var mx = -1e9, s = 0; for (var k = 0; k < 256; k++) { var v = A3[c2 * 256 + k]; if (v > mx) mx = v; s += v; } FT[c2] = mx; FT[24 + c2] = s / 256; }
    var z = [0, 0, 0];
    for (var o = 0; o < 3; o++) { var t = net.bf[o]; for (var f = 0; f < 48; f++) t += net.wf[o * 48 + f] * FT[f]; z[o] = t; }
    var mz = Math.max(z[0], z[1], z[2]), e = z.map(function (v) { return Math.exp(v - mz); }), se = e[0] + e[1] + e[2];
    return [e[0] / se, e[1] / se, e[2] / se];
  }
  function vote(nets, frame) { var p = [0, 0, 0]; for (var k = 0; k < nets.length; k++) { var q = run(nets[k], frame); p[0] += q[0]; p[1] += q[1]; p[2] += q[2]; } return [p[0] / nets.length, p[1] / nets.length, p[2] / nets.length]; }
  return { load: load, run: run, vote: vote };
})();
if (typeof module !== 'undefined') module.exports = YNet;
