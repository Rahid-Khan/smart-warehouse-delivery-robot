import { useEffect, useRef } from "react";
import type { Snapshot } from "../api";

/**
 * Isometric warehouse renderer (FleetMind-style live view).
 * Backend snapshot is the only source of truth; the AMR glides smoothly
 * between backend cells and snaps on teleport (new episode).
 */
export function IsoCanvas({ snap }: { snap: Snapshot }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const snapRef = useRef(snap);
  snapRef.current = snap;
  const display = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    let raf = 0;

    const draw = (now: number) => {
      const s = snapRef.current;
      const W = canvas.clientWidth, H = canvas.clientHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== W * dpr) { canvas.width = W * dpr; canvas.height = H * dpr; }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);

      const tw = Math.min(Math.max(W - 700, 560) / ((s.width + s.height) / 2), H / 8.2, 96);
      const th = tw / 2;
      const ox = W / 2, oy = H * 0.13;
      const iso = (x: number, y: number, z = 0) =>
        [ox + (x - y) * tw / 2, oy + (x + y) * th / 2 - z] as const;
      const poly = (pts: readonly (readonly [number, number])[], fill: string) => {
        ctx.fillStyle = fill;
        ctx.beginPath();
        pts.forEach(([px, py], i) => i ? ctx.lineTo(px, py) : ctx.moveTo(px, py));
        ctx.closePath(); ctx.fill();
      };
      const tile = (x: number, y: number, z = 0) =>
        [iso(x, y, z), iso(x + 1, y, z), iso(x + 1, y + 1, z), iso(x, y + 1, z)] as const;

      // Slab sides + floor
      const depth = 26;
      poly([iso(0, s.height), iso(s.width, s.height),
            iso(s.width, s.height, -depth), iso(0, s.height, -depth)], "#D8DCE8");
      poly([iso(s.width, 0), iso(s.width, s.height),
            iso(s.width, s.height, -depth), iso(s.width, 0, -depth)], "#C6CCDD");
      for (let x = 0; x < s.width; x++)
        for (let y = 0; y < s.height; y++) {
          poly(tile(x, y), (x + y) % 2 ? "#F4F5FA" : "#ECEEF6");
          ctx.strokeStyle = "rgba(160,168,195,0.35)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          tile(x, y).forEach(([px, py], i) => i ? ctx.lineTo(px, py) : ctx.moveTo(px, py));
          ctx.closePath(); ctx.stroke();
        }

      // Aisle guide markings along the floor border
      ctx.strokeStyle = "rgba(56,189,248,0.55)";
      ctx.lineWidth = 2; ctx.setLineDash([7, 7]);
      ctx.lineDashOffset = -now / 60;
      ctx.beginPath();
      [iso(0.5, 0.5, 1), iso(s.width - 0.5, 0.5, 1),
       iso(s.width - 0.5, s.height - 0.5, 1), iso(0.5, s.height - 0.5, 1)]
        .forEach(([px, py], i) => i ? ctx.lineTo(px, py) : ctx.moveTo(px, py));
      ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);

      // Back walls with dock doors
      const wallH = tw * 0.95;
      poly([iso(0, 0), iso(s.width, 0), iso(s.width, 0, wallH), iso(0, 0, wallH)],
           "rgba(226,230,242,0.85)");
      poly([iso(0, 0), iso(0, s.height), iso(0, s.height, wallH), iso(0, 0, wallH)],
           "rgba(214,220,236,0.85)");
      ctx.strokeStyle = "rgba(150,160,190,0.5)";
      ctx.strokeRect(0, 0, 0, 0);
      for (let wx = 0.6; wx < 6.6; wx += 1.5) {
        poly([iso(wx, 0), iso(wx + 1, 0), iso(wx + 1, 0, wallH * 0.62),
              iso(wx, 0, wallH * 0.62)], "rgba(186,225,250,0.75)");
      }
      for (const [dx, label] of [[7.4, "A1"], [8.8, "A2"]] as const) {
        poly([iso(dx, 0), iso(dx + 1.1, 0), iso(dx + 1.1, 0, wallH * 0.72),
              iso(dx, 0, wallH * 0.72)], "#B9C1D6");
        const [lx, ly] = iso(dx + 0.55, 0, wallH * 0.85);
        ctx.fillStyle = "#5B6478";
        ctx.font = `600 ${Math.max(11, tw * 0.24)}px Inter, system-ui, sans-serif`;
        ctx.textAlign = "center";
        ctx.fillText(label, lx, ly);
      }

      const pathDots = (path: number[][] | null, color: string, flow: boolean) => {
        if (!path || path.length < 2) return;
        ctx.fillStyle = color;
        for (let i = 0; i < path.length - 1; i++) {
          const [ax, ay] = iso(path[i][0] + 0.5, path[i][1] + 0.5, 2);
          const [bx, by] = iso(path[i + 1][0] + 0.5, path[i + 1][1] + 0.5, 2);
          const steps = 4;
          for (let k = 0; k < steps; k++) {
            const t = (k + (flow ? (now / 350) % 1 : 0)) / steps;
            ctx.globalAlpha = flow ? 0.45 + 0.55 * Math.sin(t * Math.PI) : 0.9;
            ctx.beginPath();
            ctx.arc(ax + (bx - ax) * t, ay + (by - ay) * t, flow ? 2.6 : 3.2, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.globalAlpha = 1;
      };
      pathDots(s.planned_path, "#38BDF8", true);
      pathDots(s.executed_path, "#8B7CF6", false);

      // Shelves as isometric rack boxes with cartons
      const box = (x: number, y: number, w: number, d: number, h: number,
                   top: string, left: string, right: string) => {
        poly([iso(x, y + d), iso(x + w, y + d), iso(x + w, y + d, h), iso(x, y + d, h)], left);
        poly([iso(x + w, y), iso(x + w, y + d), iso(x + w, y + d, h), iso(x + w, y, h)], right);
        poly([iso(x, y, h), iso(x + w, y, h), iso(x + w, y + d, h), iso(x, y + d, h)], top);
      };
      const shelfSet = new Set(s.shelves.map(([x, y]) => `${x},${y}`));
      const drawables: { depth: number; fn: () => void }[] = [];
      for (const [x, y] of s.shelves) {
        drawables.push({ depth: x + y, fn: () => {
          const h = tw * 0.52;
          box(x + 0.08, y + 0.08, 0.84, 0.84, h, "#EDF0F7", "#C3CADF", "#D3D9EA");
          for (const lvl of [0.34, 0.62]) {
            const z = h * lvl;
            const [ax, ay] = iso(x + 0.08, y + 0.92, z);
            const [bx, by] = iso(x + 0.92, y + 0.92, z);
            ctx.strokeStyle = "rgba(120,130,160,0.55)";
            ctx.lineWidth = 2;
            ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
          }
          const tones = [["#F4F1E8", "#DCD4C2", "#EAE3D3"],
                         ["#EEF2F7", "#CBD6E4", "#DCE5F0"],
                         ["#F7EFE4", "#E3D2B8", "#EFE0C9"]];
          const tone = tones[(x * 7 + y * 13) % 3];
          box(x + 0.2, y + 0.2, 0.6, 0.6, h + tw * (0.1 + ((x + y) % 3) * 0.045),
              tone[0], tone[1], tone[2]);
          ctx.strokeStyle = "rgba(100,112,148,0.65)";
          ctx.lineWidth = 2.4;
          for (const [ux, uy] of [[x + 0.08, y + 0.92], [x + 0.92, y + 0.92]] as const) {
            const [ax, ay] = iso(ux, uy);
            const [bx, by] = iso(ux, uy, h);
            ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
          }
        }});
      }

      const pin = (pos: number[] | null, label: string, color: string) => {
        if (!pos) return;
        const bob = Math.sin(now / 450) * 3;
        const [px, py] = iso(pos[0] + 0.5, pos[1] + 0.5, tw * 0.62 + bob);
        ctx.save();
        ctx.shadowColor = "rgba(80,70,180,0.35)";
        ctx.shadowBlur = 8; ctx.shadowOffsetY = 3;
        ctx.fillStyle = "#FFFFFF";
        ctx.beginPath(); ctx.arc(px, py, tw * 0.21, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
        ctx.fillStyle = color;
        ctx.font = `700 ${tw * 0.24}px Inter, system-ui, sans-serif`;
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(label, px, py + 1);
        ctx.strokeStyle = color; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(px, py + tw * 0.21);
        ctx.lineTo(px, py + tw * 0.42 - bob); ctx.stroke();
      };
      if (s.charger) drawables.push({ depth: s.charger[0] + s.charger[1], fn: () => {
        box(s.charger![0] + 0.15, s.charger![1] + 0.15, 0.7, 0.7, tw * 0.3,
            "#FEF3C7", "#FDE68A", "#FCD34D");
        pin(s.charger, "⚡", "#D97706");
      }});
      if (!s.carrying) drawables.push({ depth: s.pickup[0] + s.pickup[1] + 0.1,
        fn: () => pin(s.pickup, "P", "#7C6CF0") });
      drawables.push({ depth: s.drop[0] + s.drop[1] + 0.1,
        fn: () => pin(s.drop, "D", "#16A36A") });

      // Robot glide
      const [rx, ry] = s.robot;
      if (!display.current ||
          Math.hypot(display.current.x - rx, display.current.y - ry) > 1.6) {
        display.current = { x: rx, y: ry };
      } else {
        display.current.x += (rx - display.current.x) * 0.2;
        display.current.y += (ry - display.current.y) * 0.2;
      }
      const dx = display.current.x, dy = display.current.y;
      drawables.push({ depth: dx + dy + 0.2, fn: () => {
        const [cx, cy] = iso(dx + 0.5, dy + 0.5, 2);
        const halo = ctx.createRadialGradient(cx, cy, 4, cx, cy, tw * 0.85);
        halo.addColorStop(0, "rgba(56,189,248,0.4)");
        halo.addColorStop(1, "rgba(56,189,248,0)");
        ctx.fillStyle = halo;
        ctx.beginPath(); ctx.ellipse(cx, cy, tw * 0.85, tw * 0.42, 0, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "rgba(40,45,80,0.22)";
        ctx.beginPath(); ctx.ellipse(cx, cy + 3, tw * 0.42, tw * 0.2, 0, 0, Math.PI * 2); ctx.fill();
        const h = tw * 0.3;
        box(dx + 0.08, dy + 0.08, 0.84, 0.84, h, "#FFFFFF", "#2F3750", "#4A5470");
        box(dx + 0.26, dy + 0.26, 0.48, 0.48, h + tw * 0.1, "#EAF6FF", "#C7D8EA", "#DCEAF6");
        const [tx, ty] = iso(dx + 0.5, dy + 0.5, h + tw * 0.12);
        ctx.fillStyle = "#0EA5B7";
        ctx.beginPath(); ctx.arc(tx, ty, tw * 0.07, 0, Math.PI * 2); ctx.fill();
        if (s.carrying)
          box(dx + 0.32, dy + 0.32, 0.36, 0.36, h + tw * 0.34,
              "#F5EFE2", "#D9CDB2", "#E9DFC9");
        pin([dx, dy], "▣", "#7C6CF0");
      }});

      drawables.sort((a, b) => a.depth - b.depth).forEach((d) => d.fn());
      void shelfSet;
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, []);

  return <canvas ref={ref} className="iso-canvas" />;
}
