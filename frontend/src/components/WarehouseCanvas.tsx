import { useEffect, useRef } from "react";
import type { Snapshot } from "../api";

/**
 * Animated warehouse renderer.
 *
 * The backend snapshot is the only source of truth for positions; this
 * component merely interpolates the robot smoothly between the previous
 * and current backend cells so movement looks continuous. It never
 * invents steps: if the robot teleports (new episode / moved cells) the
 * display snaps instead of gliding across the warehouse.
 */
export function WarehouseCanvas({
  snap, size = 520, onCellClick,
}: {
  snap: Snapshot;
  size?: number;
  onCellClick?: (x: number, y: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const snapRef = useRef(snap);
  snapRef.current = snap;
  const display = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    let raf = 0;

    const draw = (now: number) => {
      const s = snapRef.current;
      const cell = size / Math.max(s.width, s.height);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, size, size);

      // Floor
      for (let x = 0; x < s.width; x++) {
        for (let y = 0; y < s.height; y++) {
          ctx.fillStyle = (x + y) % 2 ? "#FFFFFF" : "#F1F5F9";
          ctx.fillRect(x * cell, y * cell, cell, cell);
          ctx.strokeStyle = "#E5EAF1";
          ctx.strokeRect(x * cell + 0.5, y * cell + 0.5, cell, cell);
        }
      }

      const centre = ([x, y]: number[]) => [(x + 0.5) * cell, (y + 0.5) * cell] as const;

      // BFS reference path: animated dashes flowing toward the target
      if (s.planned_path && s.planned_path.length > 1) {
        ctx.strokeStyle = "rgba(37,99,235,0.5)";
        ctx.lineWidth = 3;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.setLineDash([7, 7]);
        ctx.lineDashOffset = -(now / 40) % 14;
        ctx.beginPath();
        s.planned_path.forEach((p, i) => {
          const [px, py] = centre(p);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Executed trail: solid line + fading step dots
      if (s.executed_path.length > 1) {
        ctx.strokeStyle = "rgba(22,163,106,0.85)";
        ctx.lineWidth = 3;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        s.executed_path.forEach((p, i) => {
          const [px, py] = centre(p);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.stroke();
        s.executed_path.forEach((p, i) => {
          const [px, py] = centre(p);
          const age = s.executed_path.length - i;
          ctx.fillStyle = `rgba(22,163,106,${Math.max(0.12, 0.75 - age * 0.05)})`;
          ctx.beginPath();
          ctx.arc(px, py, 3, 0, Math.PI * 2);
          ctx.fill();
        });
      }

      // Shelves: rounded blocks with a shelf line
      for (const [x, y] of s.shelves) {
        ctx.fillStyle = "#CBD5E1";
        ctx.beginPath();
        ctx.roundRect(x * cell + 3, y * cell + 3, cell - 6, cell - 6, 6);
        ctx.fill();
        ctx.fillStyle = "#94A3B8";
        ctx.beginPath();
        ctx.roundRect(x * cell + 7, y * cell + cell / 2 - 2, cell - 14, 4, 2);
        ctx.fill();
      }

      const marker = (pos: number[] | null, label: string, fill: string) => {
        if (!pos) return;
        const [px, py] = centre(pos);
        ctx.save();
        ctx.shadowColor = "rgba(23,32,51,0.25)";
        ctx.shadowBlur = 6;
        ctx.shadowOffsetY = 2;
        ctx.fillStyle = fill;
        ctx.beginPath();
        ctx.arc(px, py, cell * 0.34, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
        ctx.fillStyle = "#FFFFFF";
        ctx.font = `bold ${cell * 0.36}px Inter, system-ui, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, px, py + 1);
      };

      // Pulsing ring on the current target (pickup, then drop)
      const target = s.carrying ? s.drop : s.pickup;
      if (!s.done && target) {
        const [tx, ty] = centre(target);
        const phase = (now % 1600) / 1600;
        ctx.strokeStyle = s.carrying
          ? `rgba(22,163,106,${0.65 * (1 - phase)})`
          : `rgba(234,88,12,${0.65 * (1 - phase)})`;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(tx, ty, cell * (0.38 + phase * 0.34), 0, Math.PI * 2);
        ctx.stroke();
      }

      marker(s.charger, "⚡", "#D97706");
      if (!s.carrying) marker(s.pickup, "P", "#EA580C");
      marker(s.drop, "D", "#16A36A");

      // Robot: smooth glide toward the latest backend cell
      const [rx, ry] = s.robot;
      if (!display.current ||
          Math.hypot(display.current.x - rx, display.current.y - ry) > 1.6) {
        display.current = { x: rx, y: ry };
      } else {
        const k = 0.22; // easing factor per frame (~60fps)
        display.current.x += (rx - display.current.x) * k;
        display.current.y += (ry - display.current.y) * k;
        if (Math.abs(rx - display.current.x) < 0.002) display.current.x = rx;
        if (Math.abs(ry - display.current.y) < 0.002) display.current.y = ry;
      }
      const px = (display.current.x + 0.5) * cell;
      const py = (display.current.y + 0.5) * cell;

      // Soft halo + shadow so the robot reads as the tracked object
      const halo = ctx.createRadialGradient(px, py, cell * 0.1, px, py, cell * 0.75);
      halo.addColorStop(0, "rgba(37,99,235,0.28)");
      halo.addColorStop(1, "rgba(37,99,235,0)");
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(px, py, cell * 0.75, 0, Math.PI * 2);
      ctx.fill();

      ctx.save();
      ctx.shadowColor = "rgba(37,99,235,0.45)";
      ctx.shadowBlur = 10;
      ctx.shadowOffsetY = 3;
      ctx.fillStyle = "#2563EB";
      ctx.beginPath();
      ctx.arc(px, py, cell * 0.36, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(px, py, cell * 0.36, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = "#FFFFFF";
      ctx.font = `bold ${cell * 0.34}px Inter, system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("R", px, py + 1);

      // Heading chevron from the last backend action
      const dirs: Record<string, [number, number]> = {
        up: [0, -1], down: [0, 1], left: [-1, 0], right: [1, 0],
      };
      const dir = s.last_action ? dirs[s.last_action] : undefined;
      if (dir && !s.done) {
        const hx = px + dir[0] * cell * 0.52;
        const hy = py + dir[1] * cell * 0.52;
        ctx.fillStyle = "#2563EB";
        ctx.save();
        ctx.translate(hx, hy);
        ctx.rotate(Math.atan2(dir[1], dir[0]));
        ctx.beginPath();
        ctx.moveTo(cell * 0.13, 0);
        ctx.lineTo(-cell * 0.09, cell * 0.1);
        ctx.lineTo(-cell * 0.09, -cell * 0.1);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      if (s.carrying) {
        ctx.fillStyle = "#EA580C";
        ctx.beginPath();
        ctx.roundRect(px + cell * 0.18, py - cell * 0.44, cell * 0.26, cell * 0.26, 3);
        ctx.fill();
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }

      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [size]);

  return (
    <canvas
      ref={ref}
      width={size}
      height={size}
      style={{ width: size, height: size }}
      className="warehouse-canvas"
      onClick={(e) => {
        if (!onCellClick) return;
        const rect = (e.target as HTMLCanvasElement).getBoundingClientRect();
        const cell = rect.width / Math.max(snap.width, snap.height);
        onCellClick(
          Math.floor((e.clientX - rect.left) / cell),
          Math.floor((e.clientY - rect.top) / cell),
        );
      }}
    />
  );
}

export function WarehouseLegend() {
  const items: [string, string][] = [
    ["#2563EB", "Robot (live tracked)"], ["#EA580C", "Pickup"],
    ["#16A36A", "Drop"], ["#D97706", "Charger"], ["#CBD5E1", "Shelf"],
    ["rgba(37,99,235,0.5)", "BFS reference path"],
    ["rgba(22,163,106,0.9)", "Executed trail"],
  ];
  return (
    <div className="legend warehouse-legend">
      {items.map(([color, label]) => (
        <span key={label}><i style={{ background: color }} />{label}</span>
      ))}
    </div>
  );
}
