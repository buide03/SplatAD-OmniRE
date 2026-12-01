(() => {
  // Mesh versus RGB for clearly visible pedestrians, from `evaluate --probes` panels (metrics.json of the R3 render).
  const cameraNames = {front: "Trước", front_left: "Trước trái", front_right: "Trước phải", left: "Trái",
    right: "Phải", back: "Sau"};
  const panelLabels = {gt: "RGB gốc", initial: "Mesh khởi tạo", current: "Mesh hiệu chỉnh"};
  // "Clear": tall enough, fully inside the 1920×1080 image, and not hidden behind a nearer annotated person.
  const IMAGE = [1920, 1080];
  const MAX_COVER = 0.3;
  const status = byId("probe-status");
  const summary = byId("probe-summary");
  const grid = byId("probe-grid");
  let report;
  let run;
  let requestKey;
  let revision = 0;

  function annotate(observations) {
    const frames = new Map();
    for (const row of observations) {
      const key = `${row.camera}/${row.frame}`;
      frames.set(key, [...(frames.get(key) ?? []), row]);
    }
    for (const row of observations) {
      const [x1, y1, x2, y2] = row.bbox_xyxy;
      const area = Math.max((x2 - x1) * (y2 - y1), 1);
      row.cover = Math.max(0, ...frames.get(`${row.camera}/${row.frame}`)
        .filter(other => other !== row && other.distance_m < row.distance_m)
        .map(({bbox_xyxy: [a1, b1, a2, b2]}) =>
          Math.max(0, Math.min(x2, a2) - Math.max(x1, a1)) * Math.max(0, Math.min(y2, b2) - Math.max(y1, b1)) / area));
      row.cut = x1 <= 0 || y1 <= 0 || x2 >= IMAGE[0] || y2 >= IMAGE[1];
    }
  }

  function clearCrops() {
    const minimum = Number(byId("probe-clarity").value);
    return report.observations.filter(row => row.panels?.current && row.panels?.gt && row.bbox_height_px >= minimum
      && !row.cut && row.cover <= MAX_COVER && row.limbs_visible !== false)
      .sort((a, b) => b.bbox_height_px - a.bbox_height_px);
  }

  function card(row) {
    const item = element("article", undefined, "probe-card");
    const head = element("div", undefined, "probe-card-head");
    head.append(element("span", `${cameraNames[row.camera] ?? row.camera} · Frame ${row.frame} · ${row.uuid.slice(0, 8)}`
      + ` · ${decimal(row.bbox_height_px, 0)} px · ${decimal(row.distance_m, 1)} m`));
    const jump = element("button", "Tới khung hình", "quiet-button");
    jump.type = "button";
    jump.addEventListener("click", () => window.dispatchEvent(new CustomEvent("splatad:jump", {detail: row})));
    head.append(jump);
    const panels = element("div", undefined, "pose-panels probe-panels");
    for (const [key, label] of Object.entries(panelLabels)) {
      if (!row.panels[key]) continue;
      const figure = element("figure");
      const image = element("img");
      image.src = artifact(row.panels[key], run);
      image.alt = label;
      image.loading = "lazy";
      figure.append(image, element("figcaption", label));
      panels.append(figure);
    }
    item.append(head, panels);
    return item;
  }

  function draw() {
    grid.replaceChildren();
    summary.hidden = !report;
    status.hidden = Boolean(report);
    if (!report) {
      status.textContent = "Bản render R3 của cảnh này chưa có ảnh mesh theo người (evaluate --probes).";
      return;
    }
    const crops = clearCrops();
    summary.textContent = `${variantLabel(run)} · bước ${decimal(run.step, 0)} · ${decimal(crops.length, 0)} crop`
      + ` của ${decimal(new Set(crops.map(row => row.uuid)).size, 0)} người rõ`
      + ` (cao ≥ ${byId("probe-clarity").value} px, không chạm mép ảnh, bị người gần hơn che ≤ ${MAX_COVER * 100}%)`
      + " · Người to nhất trước";
    grid.append(...crops.map(card));
  }

  async function update({detail: {views}}) {
    const chosen = views?.R3?.metrics ? views.R3 : null;
    const key = chosen ? `${chosen.path}/${chosen.metrics}` : "";
    if (key === requestKey) return;
    requestKey = key;
    const revisionAtRequest = ++revision;
    let loaded = null;
    if (chosen) {
      try {
        loaded = await loadJson(artifact(chosen.metrics, chosen));
        annotate(loaded.observations);
      } catch {
        requestKey = undefined;
      }
    }
    if (revisionAtRequest !== revision) return;
    report = loaded;
    run = chosen;
    draw();
  }

  byId("probe-clarity").addEventListener("change", draw);
  window.addEventListener("splatad:scene", update);
})();
