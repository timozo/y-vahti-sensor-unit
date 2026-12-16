import json, os
t = open('template.html').read(); d = json.load(open('data.json')); labs = d.pop('labnames')
out = t.replace('/*__DATA__*/', json.dumps(d, separators=(',', ':')).replace('</', '<\\/')).replace('/*__NETJS__*/', open('net.js').read().replace("if (typeof module !== 'undefined') module.exports = YNet;", '')).replace('/*__LABELS__*/[]', json.dumps(labs))
open('sensor-unit-view.html', 'w').write(out); print('html MB', round(os.path.getsize('sensor-unit-view.html') / 1e6, 2))
