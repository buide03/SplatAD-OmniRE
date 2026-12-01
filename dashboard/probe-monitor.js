(() => {
  // Per-person probe metrics from `evaluate --probes` (metrics.json next to a rendered checkpoint).
  const models = ["SplatAD", "R2", "R3", "OmniRe"];
  const bins = [["near", "Gần"], ["mid", "Vừa"], ["far", "Xa"], ["all", "Tất cả"]];
  const binNames = Object.fromEntries(bins);
  const cameraNames = {front: "Trước", front_left: "Trước trái", front_right: "Trước phải", left: "Trái",
    right: "Phải", back: "Sau"};
  const panelLabels = {gt: "RGB gốc", render: "Render", error: "Sai số ×3", initial: "Mesh khởi tạo",
    current: "Mesh sau train"};
  const scopeFilters = {
    all: () => true,
    smpl: row => row.comparison_eligible,
    plain: row => !row.comparison_eligible,
  };
  const status = byId("probe-status");
  const view = byId("probe-results");
  let reports = {};
  let runs = {};
  let requestKey;
  let revision = 0;

  const rowKey = row => `${row.uuid}/${row.camera}/${row.frame}`;
  const mean = values => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : NaN;
  const median = values => {
    if (!values.length) return NaN;
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  };
  const finite = (rows, key) => rows.map(row => row[key]).filter(Number.isFinite);

  function shared() {
    // Several models are compared only on the crops every one of them measured.
    const sets = Object.values(reports).map(report => new Set(report.observations.map(rowKey)));
    return sets.length > 1 ? key => sets.every(set => set.has(key)) : () => true;
  }

  function rows(name) {
    const filter = scopeFilters[byId("probe-scope").value] ?? scopeFilters.all;
    const common = shared();
    return reports[name].observations.filter(row => filter(row) && common(rowKey(row)));
  }

  function drawTable() {
    const table = byId("probe-values");
    for (const previous of [...table.tBodies]) previous.remove();
    const present = models.filter(name => reports[name]);
    for (const [bin, label] of bins) {
      const body = table.createTBody();
      present.forEach((name, index) => {
        const selected = rows(name).filter(row => bin === "all" || row.bin === bin);
        const row = body.insertRow();
        if (index === 0) {
          const title = element("th", label);
          title.scope = "rowgroup";
          title.rowSpan = present.length;
          row.append(title);
        }
        const cells = [
          name === "SplatAD" ? "SplatAD gốc" : name,
          decimal(selected.length, 0),
          decimal(new Set(selected.map(item => item.uuid)).size, 0),
          `${decimal(mean(finite(selected, "psnr_db")), 2)} dB`,
          decimal(mean(finite(selected, "ssim")), 3),
          decimal(mean(finite(selected, "lpips")), 3),
          `${decimal(median(finite(selected, "range_mae_m")), 2)} m`,
          `${decimal(median(finite(selected, "bbox_height_px")), 0)} px`,
        ];
        cells.forEach((text, column) => {
          const cell = element("td", selected.length || column < 2 ? text : "—");
          if (column === 3) cell.className = "quality-current";
          row.append(cell);
        });
      });
    }
  }

  function observationLabel(row) {
    return `${binNames[row.bin] ?? row.bin} · ${cameraNames[row.camera] ?? row.camera} · Frame ${row.frame}`
      + ` · ${row.uuid.slice(0, 8)} · ${decimal(row.psnr_db, 1)} dB`;
  }

  function drawObservations() {
    const name = byId("probe-model").value;
    const report = reports[name];
    const select = byId("probe-observation");
    if (!report) {
      options(select, [], "");
      drawObservation();
      return;
    }
    const order = byId("probe-sort").value;
    const list = rows(name).slice().sort(order === "worst"
      ? (a, b) => a.psnr_db - b.psnr_db
      : (a, b) => a.frame - b.frame || a.camera.localeCompare(b.camera) || a.uuid.localeCompare(b.uuid));
    const previous = select.value;
    options(select, list.map(row => [rowKey(row), observationLabel(row)]), previous, "Không có crop");
    drawObservation();
  }

  function drawObservation() {
    const name = byId("probe-model").value;
    const report = reports[name];
    const row = report?.observations.find(item => rowKey(item) === byId("probe-observation").value);
    const gallery = byId("probe-panels");
    gallery.replaceChildren();
    byId("probe-detail").textContent = row ? `${name} · ${cameraNames[row.camera] ?? row.camera} · Frame ${row.frame}`
      + ` · ${row.uuid}` : "";
    if (!row) {
      byId("probe-fit").hidden = true;
      return;
    }
    const images = Object.entries(panelLabels).map(([key, label]) => [row.panels?.[key], label]);
    if (row.lidar_panel) images.push([row.lidar_panel, `LiDAR scan ${row.scan}`]);
    for (const [path, label] of images) {
      if (!path) continue;
      const figure = element("figure");
      const image = element("img");
      image.src = artifact(path, runs[name]);
      image.alt = label;
      image.loading = "lazy";
      figure.append(image, element("figcaption", label));
      gallery.append(figure);
    }
    const fit = [
      ["PSNR ↑", `${decimal(row.psnr_db, 2)} dB`, "Trên bbox người"],
      ["SSIM ↑", decimal(row.ssim, 3), "Trên bbox người"],
      ["LPIPS ↓", decimal(row.lpips, 3), "Trên crop có ngữ cảnh quanh người"],
      ["Lệch LiDAR ↓", `${decimal(row.range_mae_m, 2)} m`, `${decimal(row.lidar_hits, 0)} điểm LiDAR trong hộp`],
      ["Khoảng cách", `${decimal(row.distance_m, 1)} m`, `Nhóm ${binNames[row.bin] ?? row.bin}`],
      ["Cao bbox", `${decimal(row.bbox_height_px, 0)} px`, row.bbox_source ?? ""],
      ["SMPL", row.comparison_eligible ? "Có" : "Không",
        row.comparison_eligible ? "Người này có mô hình SMPL trong lượt train" : "Người này dựng bằng Gaussian thường"],
    ];
    if (Number.isFinite(row.reprojection_mae_px)) {
      fit.push(["Lệch khớp xương ↓", `${decimal(row.reprojection_mae_px, 1)} px`, `${row.keypoint_count} điểm có nhãn`]);
    }
    const list = byId("probe-fit");
    list.hidden = false;
    list.replaceChildren(...fit.map(([label, value, title]) => {
      const item = element("div");
      item.append(element("dt", label), element("dd", value));
      if (title) item.title = title;
      return item;
    }));
  }

  function draw() {
    const present = models.filter(name => reports[name]);
    view.hidden = !present.length;
    status.hidden = !view.hidden;
    if (view.hidden) {
      status.textContent = "Lượt render này chưa có metric theo người (evaluate --probes).";
      return;
    }
    const first = reports[present[0]];
    const smpl = first.observations.filter(row => row.comparison_eligible).length;
    byId("probe-summary").textContent = `${decimal(first.observations.length, 0)} crop cố định của`
      + ` ${decimal(new Set(first.observations.map(row => row.uuid)).size, 0)} người · ${decimal(smpl, 0)} crop có SMPL`
      + (present.length > 1 ? " · So sánh trên các crop mọi mô hình cùng đo" : "")
      + " · Lệch LiDAR và cao bbox là trung vị, các cột khác là trung bình";
    options(byId("probe-model"), present.map(name => [name, name === "SplatAD" ? "SplatAD gốc" : name]),
      byId("probe-model").value || present.at(-1));
    byId("probe-model").hidden = present.length < 2;
    drawTable();
    drawObservations();
  }

  async function update({detail: {render, views}}) {
    const chosen = models.map(name => views?.[name]).filter(run => run?.metrics &&
      (!render?.manifest_sha256 || run.manifest_sha256 === render.manifest_sha256));
    const key = chosen.map(run => `${run.path}/${run.metrics}`).join("|");
    if (key === requestKey) return;
    requestKey = key;
    const revisionAtRequest = ++revision;
    const results = await Promise.allSettled(chosen.map(run => loadJson(artifact(run.metrics, run))));
    if (revisionAtRequest !== revision) return;
    if (results.some(result => result.status === "rejected")) requestKey = undefined;
    reports = {};
    runs = {};
    results.forEach((result, index) => {
      if (result.status !== "fulfilled") return;
      reports[chosen[index].variant] = result.value;
      runs[chosen[index].variant] = chosen[index];
    });
    draw();
  }

  byId("probe-scope").addEventListener("change", () => {
    drawTable();
    drawObservations();
  });
  byId("probe-model").addEventListener("change", drawObservations);
  byId("probe-sort").addEventListener("change", drawObservations);
  byId("probe-observation").addEventListener("change", drawObservation);
  window.addEventListener("splatad:scene", update);
})();
