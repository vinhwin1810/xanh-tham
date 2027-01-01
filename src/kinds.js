// The coral catalogue: number of variants, surface pattern, colour table [base, tip] (sRGB). Shared by placement (tools/scatter.mjs) and drawing.
// det: [polyps, brain grooves, pores, stripes] ; amp: depth of the pattern (m) ; k: size of the pattern
export const KINDS = {
  staghorn: { n: 3, det: [1, 0, 0, 0], amp: 0.004, k: 5, pal: [['#d19a58', '#ffedc8'], ['#e0a888', '#fff2e6'], ['#eb9440', '#ffdfa8'], ['#c2bc4a', '#fdf9b8']] },
  table: { n: 2, det: [1, 0, 0, 0], amp: 0.004, k: 5, pal: [['#b07a3e', '#f8dcab'], ['#c4847a', '#ffd6cc'], ['#8f9a48', '#eaf0ac'], ['#c08a3a', '#ffe7a8']] },
  brain: { n: 3, det: [0, 1, 0, 0], amp: 0.014, k: 1.7, pal: [['#c8922c', '#f2d878'], ['#8aa034', '#dcea78'], ['#cc6f40', '#ffc090'], ['#b07a94', '#f0c4d4']] },
  finger: { n: 3, det: [1, 0, 0, 0], amp: 0.003, k: 4.5, pal: [['#b56fc0', '#f2c6f6'], ['#d6a42a', '#ffec94'], ['#e07a5e', '#ffcab0'], ['#a8a884', '#f0ecca']] },
  fan: { n: 3, det: [0, 0, 0, 0], amp: 0, k: 1, pal: [['#a31a34', '#f0506a'], ['#c74d14', '#ff9a4a'], ['#7a2a92', '#cf7ae0'], ['#c48a14', '#ffd45e']] },
  plate: { n: 2, det: [0.6, 0, 0, 0.6], amp: 0.004, k: 3.5, pal: [['#cf6c38', '#ffd9b4'], ['#b0588e', '#ffc4e4'], ['#86a04a', '#e6f2a8'], ['#b0803a', '#ffe6a8']] },
  tube: { n: 2, det: [0, 0, 1, 0.3], amp: 0.007, k: 3, pal: [['#7c3ca0', '#c98ae6'], ['#d99a14', '#ffe070'], ['#d2561c', '#ffa860'], ['#b83a62', '#ff94b0']] },
  soft: { n: 2, det: [0, 0, 0, 0], amp: 0, k: 1, pal: [['#e8829c', '#ff3a78'], ['#f0b090', '#ff5a24'], ['#d0a0e0', '#b244d8'], ['#f4d8d0', '#ff8a9a']] },
  anemone: { n: 2, det: [0, 0, 0, 0], amp: 0, k: 1, pal: [['#a87848', '#f4d0a8'], ['#5c9a4a', '#f4a0d8'], ['#b8864e', '#e6b0ff'], ['#c25a4a', '#ffd8c0']] },
  leather: { n: 2, det: [0.5, 0, 0, 0], amp: 0.003, k: 5, pal: [['#cfae78', '#fff2cf'], ['#a8b268', '#f2fabe'], ['#cc9884', '#ffe2d2'], ['#c8a8c8', '#f6e4ff']] },
  whip: { n: 2, det: [0, 0, 0, 0], amp: 0, k: 1, pal: [['#b82a24', '#ff7050'], ['#d8b050', '#fff0b0'], ['#b04a8a', '#ff9ad0'], ['#d86a20', '#ffc080']] },
  barrel: { dark: 1, n: 1, det: [0, 0, 1, 0.8], amp: 0.02, k: 1.6, pal: [['#7a3a30', '#c98a78'], ['#8a5a34', '#d8b088'], ['#6a4068', '#b890b4'], ['#7a3a30', '#c98a78']] },
  clam: { n: 1, det: [0, 0, 0, 0.8], amp: 0.008, k: 2, pal: [['#2a62d8', '#40e0f0'], ['#2a9a6a', '#b0f070'], ['#7a3ad8', '#e090ff'], ['#1a8ab0', '#8affd8']] },
  rock: { dark: 1, n: 4, det: [0.3, 0, 0.6, 0], amp: 0.012, k: 1, pal: [['#8c7258', '#cbb08c'], ['#9a6c60', '#d8aa9c'], ['#86805c', '#c2ba8a'], ['#94705a', '#d2b490']] },
  stal: { dark: 1, n: 3, det: [0, 0.55, 0.25, 0.1], amp: 0.011, k: 0.9, pal: [['#7d6c56', '#d8c7a6'], ['#8a7a68', '#e2d6c0'], ['#6f6250', '#c6b598'], ['#8a7460', '#dfcaa8']] },
  star: { dark: 1, n: 2, det: [0.8, 0, 0, 0], amp: 0.003, k: 7, pal: [['#e0521c', '#ffa050'], ['#2a5ad0', '#70a8ff'], ['#c8323c', '#ff8a78'], ['#d89a20', '#ffe080']] },
  urchin: { dark: 1, n: 1, det: [0, 0, 0, 0], amp: 0, k: 1, pal: [['#1a1424', '#4a3868'], ['#2a1620', '#7a3850'], ['#1a1424', '#4a3868'], ['#141a28', '#3a5070']] },
  grass: { dark: 1, n: 2, det: [0, 0, 0, 0], amp: 0, k: 1, pal: [['#3a7a2e', '#a4d84e'], ['#2e7a4e', '#86e08a'], ['#5a8a2a', '#d0e060'], ['#3a7a2e', '#a4d84e']] },
  // second batch (reef.bin remembers the order, so new species always go at the end)
  cabbage: { nr: 1.25, n: 2, det: [0.6, 0, 0, 0.6], amp: 0.004, k: 3.5, pal: [['#b3a234', '#f6f08c'], ['#c48a34', '#ffe6a0'], ['#8ea048', '#e4f4a4'], ['#c4705a', '#ffd2b4']] },
  pillar: { n: 2, det: [1, 0, 0, 0], amp: 0.004, k: 5, pal: [['#b09a62', '#f8eec6'], ['#93a676', '#e6f4cc'], ['#b8863e', '#ffe2a0'], ['#8a98bc', '#e4ecfc']] },
  gorgon: { n: 2, det: [0.8, 0, 0, 0], amp: 0.003, k: 6, pal: [['#b89a58', '#faecb0'], ['#8a5aaa', '#e2bef4'], ['#c0749c', '#fad0e8'], ['#b8482e', '#ffb494']] },
  cup: { n: 2, det: [0, 0, 0.3, 0.3], amp: 0.003, k: 4, pal: [['#f0601a', '#ffd24a'], ['#ec6468', '#ffb46a'], ['#d43a1a', '#ffd84a'], ['#e89c14', '#fff27a']] },
  mushroom: { n: 1, det: [0, 0, 0, 0], amp: 0, k: 1, pal: [['#9a6438', '#f6dcb8'], ['#6a3f9a', '#8ee88a'], ['#b89220', '#f8e668'], ['#8a2a34', '#e88080']] },
  xmas: { dark: 1, n: 2, det: [0, 0, 0, 0], amp: 0, k: 1, pal: [['#f06a10', '#ffdcae'], ['#2448d8', '#bcd4ff'], ['#dcb80e', '#fff27a'], ['#d02a2a', '#ffd6cc']] },
  vase: { nr: 1.7, n: 2, det: [0, 0, 1, 0.3], amp: 0.006, k: 3, pal: [['#7474d0', '#d0d0ff'], ['#d06a88', '#ffcaca'], ['#b4a438', '#f6f098'], ['#a464b4', '#eecaf6']] },
  sargas: { dark: 1, n: 2, det: [0, 0, 0, 0], amp: 0, k: 1, pal: [['#86701e', '#e6c850'], ['#74782a', '#d6ce5c'], ['#8a5024', '#dca458'], ['#8a8a2c', '#ece678']] },
};
export const NAMES = Object.keys(KINDS);
// glow colours in the dark deep: pal 4..7
export const GLOW = [['#0a3a48', '#20f0e0'], ['#241050', '#8a5cff'], ['#3a0a40', '#ff5ad0'], ['#06304a', '#3aa8ff']];
