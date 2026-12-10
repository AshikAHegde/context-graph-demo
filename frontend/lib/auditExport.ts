/**
 * Client utilities for capturing live 2D/3D graph snapshots and triggering
 * browser PDF downloads for regulator-ready Audit Dossiers.
 */

export function captureGraphCanvasPng(
  target: string | HTMLElement | null = ".graph-content",
): string | null {
  if (typeof document === "undefined") return null;

  const root: HTMLElement | null =
    typeof target === "string" ? document.querySelector(target) : target;
  if (!root) return null;

  const canvases = Array.from(root.querySelectorAll("canvas"));
  // Pick the largest visible canvas inside the graph container
  let bestCanvas: HTMLCanvasElement | null = null;
  let bestArea = 0;

  for (const c of canvases) {
    const rect = c.getBoundingClientRect();
    const area = rect.width * rect.height;
    if (rect.width >= 100 && rect.height >= 100 && area > bestArea) {
      bestArea = area;
      bestCanvas = c;
    }
  }

  if (!bestCanvas) return null;

  try {
    const outCanvas = document.createElement("canvas");
    outCanvas.width = bestCanvas.width || Math.round(bestCanvas.getBoundingClientRect().width);
    outCanvas.height = bestCanvas.height || Math.round(bestCanvas.getBoundingClientRect().height);
    if (outCanvas.width < 80 || outCanvas.height < 80) return null;

    const ctx = outCanvas.getContext("2d");
    if (!ctx) return null;

    const isLight = document.documentElement.classList.contains("light");
    ctx.fillStyle = isLight ? "#eef3f8" : "#0b111b";
    ctx.fillRect(0, 0, outCanvas.width, outCanvas.height);
    ctx.drawImage(bestCanvas, 0, 0, outCanvas.width, outCanvas.height);

    const dataUrl = outCanvas.toDataURL("image/png");
    return dataUrl && dataUrl.length > 250 ? dataUrl : null;
  } catch (err) {
    console.warn("Could not capture graph canvas snapshot; falling back to vector diagram:", err);
    return null;
  }
}

export function parseFilenameFromDisposition(
  disposition?: string | null,
  fallback = "Audit_Dossier.pdf",
): string {
  if (!disposition) return fallback;
  const match = /filename\*?=(?:UTF-8''|")?([^";\n]+)"?/i.exec(disposition);
  if (match && match[1]) {
    try {
      return decodeURIComponent(match[1].replace(/"/g, "").trim());
    } catch {
      return match[1].replace(/"/g, "").trim();
    }
  }
  return fallback;
}

export function savePdfBlob(blob: Blob, filename: string): void {
  if (typeof window === "undefined") return;
  const url = window.URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => window.URL.revokeObjectURL(url), 1500);
}
