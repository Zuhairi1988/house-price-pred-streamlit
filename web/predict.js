// Ramalan Random Forest: purata ramalan semua pokok.
// `x` ialah senarai nilai ikut susunan MODEL.features.
window.predictHouse = function (x) {
  const trees = window.MODEL.trees;
  const perTree = trees.map(t => {
    let n = 0;
    while (t.l[n] !== -1) n = x[t.f[n]] <= t.t[n] ? t.l[n] : t.r[n];
    return t.v[n];
  });
  return { price: perTree.reduce((a, b) => a + b, 0) / perTree.length, perTree };
};
