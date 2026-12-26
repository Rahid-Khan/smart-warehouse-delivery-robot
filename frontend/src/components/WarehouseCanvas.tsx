import { useEffect, useRef } from "react";
import type { Snapshot } from "../api";

export function WarehouseCanvas({
  snap, size = 520, onCellClick,
}: {
  snap: Snapshot;
  size?: number;
  onCellClick?: (x: number, y: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const cell = size / Math.max(snap.width, snap.height);
    ctx.clearRect(0, 0, size, size);
    for (let x = 0; x < snap.width; x++) {
      for (let y = 0; y < snap.height; y++) {
        ctx.fillStyle = (x + y) % 2 ? "#F8FAFC" : "#F1F5F9";
        ctx.fillRect(x * cell, y * cell, cell, cell);
        ctx.strokeStyle = "#E5EAF1";
        ctx.strokeRect(x * cell + 0.5, y * cell + 0.5, cell, cell);
      }
    }
    const drawPath = (path: number[][] | null, color: string, width: number) => {
      if (!path || path.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      path.forEach(([x, y], i) => {
        const px = (x + 0.5) * cell, py = (y + 0.5) * cell;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    };
    drawPath(snap.planned_path, "rgba(37,99,235,0.45)", 3);
    drawPath(snap.executed_path, "rgba(22,163,106,0.9)", 3);
    for (const [x, y] of snap.shelves) {
      ctx.fillStyle = "#CBD5E1";
      ctx.fillRect(x * cell + 3, y * cell + 3, cell - 6, cell - 6);
      ctx.fillStyle = "#94A3B8";
      ctx.fillRect(x * cell + 6, y * cell + cell / 2 - 2, cell - 12, 4);
    }
    const marker = (pos: number[] | null, label: string, fill: string) => {
      if (!pos) return;
      const [x, y] = pos;
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc((x + 0.5) * cell, (y + 0.5) * cell, cell * 0.34, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#FFFFFF";
      ctx.font = `bold ${cell * 0.36}px system-ui`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, (x + 0.5) * cell, (y + 0.52) * cell);
    };
    marker(snap.charger, "⚡", "#D97706");
    if (!snap.carrying) marker(snap.pickup, "P", "#EA580C");
    marker(snap.drop, "D", "#16A36A");
    const [rx, ry] = snap.robot;
    ctx.fillStyle = "#2563EB";
    ctx.beginPath();
    ctx.arc((rx + 0.5) * cell, (ry + 0.5) * cell, cell * 0.36, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#FFFFFF";
    ctx.font = `bold ${cell * 0.34}px system-ui`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("R", (rx + 0.5) * cell, (ry + 0.52) * cell);
    if (snap.carrying) {
      ctx.fillStyle = "#EA580C";
      ctx.fillRect((rx + 0.68) * cell, (ry + 0.08) * cell, cell * 0.26, cell * 0.26);
    }
  }, [snap, size]);
  return (
    <canvas
      ref={ref}
      width={size}
      height={size}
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
    ["#2563EB", "Robot"], ["#EA580C", "Pickup"], ["#16A36A", "Drop"],
    ["#D97706", "Charger"], ["#CBD5E1", "Shelf"],
    ["rgba(37,99,235,0.45)", "BFS reference path"],
    ["rgba(22,163,106,0.9)", "Executed path"],
  ];
  return (
    <div className="legend warehouse-legend">
      {items.map(([color, label]) => (
        <span key={label}><i style={{ background: color }} />{label}</span>
      ))}
    </div>
  );
}
