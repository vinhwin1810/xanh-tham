// Nạp tệp và đếm từng byte, để thanh tải chạy đúng với mạng thật
import { giai, mo } from './goi.js';
export const TOTAL = 13.8e6, net = { got: 0, on: null };
export async function bytes(path) {
  const res = await fetch(new URL(path, document.baseURI)); if (!res.ok) throw new Error(`không nạp được ${path}`); if (!res.body) return res.arrayBuffer();
  const rd = res.body.getReader(), parts = []; let n = 0; for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; net.got += value.length; net.on?.(Math.min(1, net.got / TOTAL)); }
  const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return mo(await giai(out));
}
