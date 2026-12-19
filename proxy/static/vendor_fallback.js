/**
 * Offline fallback runtime for air-gapped environments where CDN React/Chart.js
 * cannot be fetched. When online, real React 18 & Chart.js 4 take precedence.
 */
(function () {
  if (!window.React || !window.ReactDOM) {
    let currentRoot = null;
    let currentContainer = null;
    let hookStates = [];
    let hookIndex = 0;
    let pendingEffects = [];

    function renderTree(vnode, container) {
      if (vnode == null || vnode === false || vnode === true) return;
      if (typeof vnode === "string" || typeof vnode === "number") {
        container.appendChild(document.createTextNode(String(vnode)));
        return;
      }
      if (Array.isArray(vnode)) {
        vnode.forEach((child) => renderTree(child, container));
        return;
      }
      if (typeof vnode.type === "function") {
        const out = vnode.type({ ...(vnode.props || {}), children: vnode.children });
        renderTree(out, container);
        return;
      }
      const el = document.createElement(vnode.type);
      const props = vnode.props || {};
      for (const [k, v] of Object.entries(props)) {
        if (k === "key" || v == null) continue;
        if (k === "ref") {
          if (typeof v === "object") v.current = el;
          else if (typeof v === "function") pendingEffects.push(() => v(el));
        } else if (k === "className") {
          el.className = v;
        } else if (k === "style" && typeof v === "object") {
          Object.assign(el.style, v);
        } else if (k === "checked" || k === "value" || k === "disabled") {
          el[k] = v;
        } else if (k.startsWith("on") && typeof v === "function") {
          const evt = k.slice(2).toLowerCase();
          el.addEventListener(evt === "change" && (el.tagName === "INPUT" || el.tagName === "TEXTAREA") && el.type !== "checkbox" && el.type !== "select-one" ? "input" : evt, v);
        } else if (typeof v !== "boolean" || v) {
          el.setAttribute(k, v === true ? "" : String(v));
        }
      }
      (vnode.children || []).forEach((ch) => renderTree(ch, el));
      container.appendChild(el);
    }

    function rerender() {
      if (!currentRoot || !currentContainer) return;
      hookIndex = 0;
      pendingEffects = [];
      currentContainer.innerHTML = "";
      renderTree(currentRoot, currentContainer);
      const effects = pendingEffects.slice();
      pendingEffects = [];
      effects.forEach((fn) => fn());
    }

    window.React = {
      createElement(type, props, ...children) {
        const flat = [];
        const push = (c) => {
          if (Array.isArray(c)) c.forEach(push);
          else flat.push(c);
        };
        children.forEach(push);
        return { type, props: props || {}, children: flat };
      },
      useState(initial) {
        const idx = hookIndex++;
        if (!(idx in hookStates)) {
          hookStates[idx] = typeof initial === "function" ? initial() : initial;
        }
        const setState = (val) => {
          const next = typeof val === "function" ? val(hookStates[idx]) : val;
          if (!Object.is(next, hookStates[idx])) {
            hookStates[idx] = next;
            rerender();
          }
        };
        return [hookStates[idx], setState];
      },
      useEffect(fn, deps) {
        const idx = hookIndex++;
        const prev = hookStates[idx];
        const changed = !prev || !deps || deps.some((d, i) => !Object.is(d, prev[i]));
        if (changed) {
          hookStates[idx] = deps || [];
          pendingEffects.push(fn);
        }
      },
      useRef(initial) {
        const idx = hookIndex++;
        if (!(idx in hookStates)) hookStates[idx] = { current: initial };
        return hookStates[idx];
      },
    };

    window.ReactDOM = {
      createRoot(container) {
        return {
          render(vnode) {
            currentRoot = vnode;
            currentContainer = container;
            rerender();
          },
        };
      },
    };
  }

  if (!window.Chart) {
    class LocalCanvasChart {
      constructor(canvas, config) {
        this.canvas = canvas;
        this.config = config;
        this.draw();
      }
      destroy() {}
      draw() {
        const c = this.canvas;
        if (!c) return;
        const rect = c.parentElement ? c.parentElement.getBoundingClientRect() : { width: 460, height: 250 };
        const w = Math.max(320, Math.floor(rect.width || 460));
        const h = Math.max(220, Math.floor(rect.height || 250));
        c.width = w;
        c.height = h;
        const ctx = c.getContext("2d");
        ctx.clearRect(0, 0, w, h);

        const type = this.config.type || "bar";
        const data = this.config.data || { labels: [], datasets: [] };
        const labels = data.labels || [];
        const datasets = data.datasets || [];
        const palette = ["#22d3ee", "#3b82f6", "#f59e0b", "#ef4444", "#a855f7", "#10b981"];

        if (!labels.length || !datasets.length) {
          ctx.fillStyle = "#64748b";
          ctx.font = "13px sans-serif";
          ctx.textAlign = "center";
          ctx.fillText("No telemetry recorded yet", w / 2, h / 2);
          return;
        }

        // Draw dataset legend at top for multi-series line/bar charts
        if ((type === "line" || type === "bar") && datasets.length > 0) {
          ctx.font = "12px sans-serif";
          ctx.textAlign = "left";
          let lx = 44;
          datasets.forEach((ds, di) => {
            if (!ds.label) return;
            const cColor = ds.borderColor || (Array.isArray(ds.backgroundColor) ? ds.backgroundColor[0] : ds.backgroundColor) || palette[di % palette.length];
            ctx.fillStyle = cColor;
            ctx.fillRect(lx, 4, 10, 10);
            ctx.fillStyle = "#cbd5e1";
            ctx.fillText(ds.label, lx + 15, 13);
            lx += ctx.measureText(ds.label).width + 34;
          });
        }

        if (type === "doughnut" || type === "pie") {
          const vals = datasets[0].data || [];
          const total = vals.reduce((a, b) => a + b, 0) || 1;
          const colors = datasets[0].backgroundColor || palette;
          const cx = Math.min(w * 0.34, 140);
          const cy = h / 2;
          const r = Math.min(cx - 20, cy - 20, 92);
          let start = -Math.PI / 2;
          vals.forEach((v, i) => {
            const slice = (v / total) * Math.PI * 2;
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.arc(cx, cy, r, start, start + slice);
            ctx.closePath();
            ctx.fillStyle = Array.isArray(colors) ? colors[i % colors.length] : palette[i % palette.length];
            ctx.fill();
            start += slice;
          });
          if (type === "doughnut") {
            ctx.beginPath();
            ctx.arc(cx, cy, r * 0.56, 0, Math.PI * 2);
            ctx.fillStyle = "#121c30";
            ctx.fill();
          }
          // Legend
          ctx.font = "12px sans-serif";
          ctx.textAlign = "left";
          labels.slice(0, 8).forEach((lbl, i) => {
            const lx = cx + r + 24;
            const ly = 28 + i * 24;
            ctx.fillStyle = Array.isArray(colors) ? colors[i % colors.length] : palette[i % palette.length];
            ctx.fillRect(lx, ly - 9, 10, 10);
            ctx.fillStyle = "#cbd5e1";
            ctx.fillText(`${lbl} (${vals[i]})`, lx + 16, ly);
          });
          return;
        }

        // Bar / Line chart
        const padL = 42, padR = 16, padT = 20, padB = 34;
        const plotW = w - padL - padR;
        const plotH = h - padT - padB;
        const allVals = datasets.flatMap((d) => d.data || []);
        const maxVal = Math.max(1, ...allVals);

        // Grid
        ctx.strokeStyle = "#1e2d4a";
        ctx.lineWidth = 1;
        ctx.fillStyle = "#94a3b8";
        ctx.font = "11px sans-serif";
        ctx.textAlign = "right";
        for (let i = 0; i <= 4; i++) {
          const y = padT + (plotH * i) / 4;
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(w - padR, y);
          ctx.stroke();
          const tick = Math.round((maxVal * (4 - i)) / 4);
          ctx.fillText(String(tick), padL - 6, y + 4);
        }

        const n = labels.length;
        const groupW = plotW / n;
        if (type === "line") {
          datasets.forEach((ds, di) => {
            const color = ds.borderColor || palette[di % palette.length];
            ctx.strokeStyle = color;
            ctx.lineWidth = 2;
            ctx.beginPath();
            (ds.data || []).forEach((v, i) => {
              const x = padL + groupW * (i + 0.5);
              const y = padT + plotH - (v / maxVal) * plotH;
              if (i === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            });
            ctx.stroke();
            (ds.data || []).forEach((v, i) => {
              const x = padL + groupW * (i + 0.5);
              const y = padT + plotH - (v / maxVal) * plotH;
              ctx.fillStyle = color;
              ctx.beginPath();
              ctx.arc(x, y, 3.5, 0, Math.PI * 2);
              ctx.fill();
            });
          });
        } else {
          const dsCount = datasets.length;
          const barW = Math.max(8, Math.min(36, (groupW * 0.7) / dsCount));
          datasets.forEach((ds, di) => {
            const colors = ds.backgroundColor || palette[di % palette.length];
            (ds.data || []).forEach((v, i) => {
              const bh = (v / maxVal) * plotH;
              const bx = padL + groupW * i + (groupW - barW * dsCount) / 2 + di * barW;
              const by = padT + plotH - bh;
              ctx.fillStyle = Array.isArray(colors) ? colors[i % colors.length] : colors;
              ctx.fillRect(bx, by, barW - 2, bh);
            });
          });
        }

        ctx.fillStyle = "#94a3b8";
        ctx.textAlign = "center";
        ctx.font = "11px sans-serif";
        labels.forEach((lbl, i) => {
          const x = padL + groupW * (i + 0.5);
          ctx.fillText(String(lbl).slice(0, 12), x, h - 10);
        });
      }
    }
    window.Chart = LocalCanvasChart;
  }
})();
