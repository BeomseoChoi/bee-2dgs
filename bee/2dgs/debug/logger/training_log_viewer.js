const state = { records: [], maxRecords: 10000, reconnectTimer: null, updateScheduled: false };
const gradientParameters = [["XYZ", "xyz"], ["Quat", "quat"], ["Scale", "log_scale"], ["SH", "sh"], ["Opacity", "opacity"]];

const charts = {
	loss: echarts.init(document.getElementById("loss-chart")),
	psnr: echarts.init(document.getElementById("psnr-chart")),
	dssim: echarts.init(document.getElementById("dssim-chart")),
	lpips: echarts.init(document.getElementById("lpips-chart")),
	gaussian: echarts.init(document.getElementById("gaussian-chart")),
	gradientNorm: echarts.init(document.getElementById("gradient-norm-chart")),
	relativeGradient: echarts.init(document.getElementById("relative-gradient-chart")),
	gradientActivity: echarts.init(document.getElementById("gradient-activity-chart")),
	lr: echarts.init(document.getElementById("lr-chart")),
	sh: echarts.init(document.getElementById("sh-chart")),
	timing: echarts.init(document.getElementById("timing-chart")),
	memory: echarts.init(document.getElementById("memory-chart"))
};

function nested(object, path) {
	return path.split(".").reduce((value, key) => value?.[key], object);
}

function finite(value) {
	return Number.isFinite(value);
}

function formatNumber(value, digits = 4) {
	if (!finite(value)) return "-";
	if (Math.abs(value) >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
	if (Math.abs(value) >= 1e3) return `${(value / 1e3).toFixed(2)}K`;
	return value.toFixed(digits);
}

function compactInteger(value) {
	if (!finite(value)) return "-";
	return Math.round(value).toLocaleString();
}

function setConnection(text, mode = "") {
	const connection = document.getElementById("connection");
	connection.className = mode;
	document.getElementById("connection-text").textContent = text;
}

function setError(message) {
	const error = document.getElementById("error");
	if (!message) {
		error.style.display = "none";
		error.textContent = "";
		return;
	}
	error.textContent = message;
	error.style.display = "block";
}

function baseXAxis() {
	return {
		type: "value", min: 1, minInterval: 1,
		axisLine: { lineStyle: { color: "#555" } },
		axisLabel: { color: "#8d949e" },
		splitLine: { lineStyle: { color: "#242930" } }
	};
}

function baseYAxis() {
	return {
		type: "value", scale: true,
		axisLine: { lineStyle: { color: "#555" } },
		axisLabel: { color: "#8d949e" },
		splitLine: { lineStyle: { color: "#242930" } }
	};
}

function baseOption() {
	return {
		animation: false,
		backgroundColor: "transparent",
		textStyle: { color: "#bbb" },
		grid: { left: 53, right: 16, top: 33, bottom: 35 },
		tooltip: { trigger: "axis", confine: true },
		legend: { top: 5, textStyle: { color: "#aaa", fontSize: 10 }, itemWidth: 16, itemHeight: 8 },
		xAxis: baseXAxis(),
		yAxis: baseYAxis(),
		dataZoom: [{ type: "inside", xAxisIndex: 0 }]
	};
}

function lineSeries(name, data, extra = {}) {
	return { name, type: "line", data, showSymbol: false, connectNulls: false, lineStyle: { width: 1.4 }, emphasis: { focus: "series" }, ...extra };
}

function seriesFromPath(path, transform = value => value, positiveOnly = false) {
	const result = [];
	for (const record of state.records) {
		const value = nested(record, path);
		if (!finite(record.iteration) || !finite(value)) continue;
		const transformed = transform(value);
		if (!finite(transformed) || (positiveOnly && transformed <= 0)) continue;
		result.push([record.iteration, transformed]);
	}
	return result;
}

function gradientSeries(field, positiveOnly = false, transform = value => value) {
	return gradientParameters.map(([label, name]) => lineSeries(label, seriesFromPath(`gradient.${name}.${field}`, transform, positiveOnly)));
}

function updateSummary() {
	const latest = state.records[state.records.length - 1];
	if (!latest) return;

	document.getElementById("iteration").textContent = `iteration ${latest.iteration}`;
	document.getElementById("summary-iteration").textContent = compactInteger(latest.iteration);
	document.getElementById("summary-n").textContent = compactInteger(latest.n);
	document.getElementById("summary-sh").textContent = latest.active_sh_degree ?? "-";
	document.getElementById("summary-loss").textContent = formatNumber(latest.loss?.total, 6);
	document.getElementById("summary-psnr").textContent = finite(latest.metric?.psnr) ? latest.metric.psnr.toFixed(2) : "-";
	document.getElementById("summary-dssim").textContent = finite(latest.metric?.dssim) ? latest.metric.dssim.toFixed(5) : "-";
	document.getElementById("summary-lpips").textContent = finite(latest.metric?.lpips) ? latest.metric.lpips.toFixed(5) : "-";
	document.getElementById("summary-time").innerHTML = finite(latest.iteration_wall_ms) ? `${latest.iteration_wall_ms.toFixed(1)}<span class="summary-unit">ms</span>` : "-";
}

function updateLossChart() {
	const option = baseOption();
	option.series = [
		lineSeries("Total", seriesFromPath("loss.total")),
		lineSeries("Photometric", seriesFromPath("loss.photometric")),
		lineSeries("DSSIM", seriesFromPath("loss.dssim")),
		lineSeries("Distortion", seriesFromPath("loss.distortion")),
		lineSeries("Weighted dist", seriesFromPath("loss.weighted_distortion")),
		lineSeries("Normal", seriesFromPath("loss.normal")),
		lineSeries("Weighted normal", seriesFromPath("loss.weighted_normal"))
	];
	charts.loss.setOption(option, true);
}

function updateMetricChart(chart, name, path) {
	const option = baseOption();
	option.grid = { left: 45, right: 9, top: 20, bottom: 32 };
	option.legend = undefined;
	option.series = [lineSeries(name, seriesFromPath(path))];
	chart.setOption(option, true);
}

function updateQualityCharts() {
	updateMetricChart(charts.psnr, "PSNR", "metric.psnr");
	updateMetricChart(charts.dssim, "DSSIM", "metric.dssim");
	updateMetricChart(charts.lpips, "LPIPS", "metric.lpips");
}

function densificationTooltip(params) {
	const report = params.data.report ?? {};
	const before = report.gaussians_before;
	const after = report.gaussians_after;
	const net = finite(before) && finite(after) ? after - before : null;
	const lines = [
		"<b>Densification</b>",
		`Iteration: ${compactInteger(params.value[0])}`,
		`Gaussians: ${compactInteger(params.value[1])}`,
		"",
		`Before: ${compactInteger(before)}`,
		`After: ${compactInteger(after)}`,
		`Net: ${net === null ? "-" : `${net >= 0 ? "+" : ""}${compactInteger(net)}`}`,
		"",
		`Cloned: ${compactInteger(report.n_cloned ?? 0)}`,
		`Split parents: ${compactInteger(report.n_split_parents ?? 0)}`,
		`Split children: ${compactInteger(report.n_split_children ?? 0)}`,
		`Pruned: ${compactInteger(report.n_pruned ?? 0)}`
	];
	return lines.join("<br>");
}

function updateGaussianChart() {
	const gaussianData = [];
	const densificationData = [];

	for (const record of state.records) {
		if (finite(record.iteration) && finite(record.n)) gaussianData.push([record.iteration, record.n]);
		if (record.densification === true && finite(record.iteration) && finite(record.n)) {
			densificationData.push({ value: [record.iteration, record.n], report: record.densification_report });
		}
	}

	const option = baseOption();
	option.tooltip = {
		trigger: "item", confine: true,
		formatter(params) {
			if (params.seriesName === "Densification") return densificationTooltip(params);
			return `Iteration: ${compactInteger(params.value[0])}<br>Gaussians: ${compactInteger(params.value[1])}`;
		}
	};
	option.series = [
		lineSeries("Gaussians", gaussianData, { step: "end" }),
		{ name: "Densification", type: "scatter", data: densificationData, symbol: "diamond", symbolSize: 12, z: 20 }
	];
	charts.gaussian.setOption(option, true);
}

function updateGradientCharts() {
	let option = baseOption();
	option.yAxis = { ...baseYAxis(), type: "log", logBase: 10 };
	option.series = gradientSeries("gradient_norm", true);
	charts.gradientNorm.setOption(option, true);

	option = baseOption();
	option.yAxis = { ...baseYAxis(), type: "log", logBase: 10 };
	option.series = gradientSeries("gradient_to_parameter_norm", true);
	charts.relativeGradient.setOption(option, true);

	option = baseOption();
	option.yAxis = {
		...baseYAxis(), min: 0, max: 100,
		axisLabel: { color: "#8d949e", formatter: value => `${value.toFixed(0)}%` }
	};
	option.series = gradientSeries("active_row_fraction", false, value => value * 100);
	charts.gradientActivity.setOption(option, true);
}

function optimizerSeries() {
	const groups = new Map();
	for (const record of state.records) {
		if (!Array.isArray(record.optimizer)) continue;
		for (const group of record.optimizer) {
			if (!finite(record.iteration) || !finite(group.lr) || group.lr <= 0) continue;
			const name = String(group.name);
			if (!groups.has(name)) groups.set(name, []);
			groups.get(name).push([record.iteration, group.lr]);
		}
	}
	return [...groups.entries()].map(([name, data]) => lineSeries(name, data));
}

function updateLearningRateChart() {
	const option = baseOption();
	option.yAxis = { ...baseYAxis(), type: "log", logBase: 10 };
	option.series = optimizerSeries();
	charts.lr.setOption(option, true);
}

function updateShChart() {
	const option = baseOption();
	option.yAxis = { ...baseYAxis(), scale: false, min: 0, minInterval: 1 };
	option.legend = undefined;
	option.series = [lineSeries("SH degree", seriesFromPath("active_sh_degree"), { step: "end", showSymbol: true, symbolSize: 4 })];
	charts.sh.setOption(option, true);
}

function updateTimingChart() {
	const option = baseOption();
	option.series = [
		lineSeries("Iteration", seriesFromPath("iteration_wall_ms")),
		lineSeries("Diagnostics", seriesFromPath("diagnostics_wall_ms"))
	];
	charts.timing.setOption(option, true);
}

function bytesToGiB(value) {
	return value / (1024 ** 3);
}

function updateMemoryChart() {
	const option = baseOption();
	option.series = [
		lineSeries("Allocated", seriesFromPath("cuda.allocated_bytes", bytesToGiB)),
		lineSeries("Reserved", seriesFromPath("cuda.reserved_bytes", bytesToGiB)),
		lineSeries("Max allocated", seriesFromPath("cuda.max_allocated_bytes", bytesToGiB)),
		lineSeries("Max reserved", seriesFromPath("cuda.max_reserved_bytes", bytesToGiB))
	];
	charts.memory.setOption(option, true);
}

function updateDashboard() {
	state.updateScheduled = false;
	updateSummary();
	updateLossChart();
	updateQualityCharts();
	updateGaussianChart();
	updateGradientCharts();
	updateLearningRateChart();
	updateShChart();
	updateTimingChart();
	updateMemoryChart();
}

function scheduleDashboardUpdate() {
	if (state.updateScheduled) return;
	state.updateScheduled = true;
	requestAnimationFrame(updateDashboard);
}

function trimRecords() {
	if (state.records.length <= state.maxRecords) return;
	state.records.splice(0, state.records.length - state.maxRecords);
}

function replaceRecords(records) {
	state.records = Array.isArray(records) ? records.slice(-state.maxRecords) : [];
	scheduleDashboardUpdate();
}

function appendRecords(records) {
	if (!Array.isArray(records) || records.length === 0) return;
	state.records.push(...records);
	trimRecords();
	scheduleDashboardUpdate();
}

async function loadBootstrap() {
	const response = await fetch("/api/bootstrap", { cache: "no-store" });
	if (!response.ok) throw new Error(await response.text());
	const bootstrap = await response.json();
	state.maxRecords = bootstrap.max_records ?? state.maxRecords;
	document.getElementById("log-path").textContent = bootstrap.log_path ?? "";
	replaceRecords(bootstrap.records);
	setError(bootstrap.error);
	return bootstrap;
}

function scheduleReconnect() {
	if (state.reconnectTimer !== null) return;
	state.reconnectTimer = setTimeout(async () => {
		state.reconnectTimer = null;
		try {
			await loadBootstrap();
			connectWebSocket();
		} catch (error) {
			setConnection("RECONNECTING", "error");
			setError(String(error));
			scheduleReconnect();
		}
	}, 1000);
}

function connectWebSocket() {
	const protocol = location.protocol === "https:" ? "wss" : "ws";
	const socket = new WebSocket(`${protocol}://${location.host}/ws/log`);

	socket.onopen = () => {
		setConnection("LIVE", "live");
		setError(null);
	};

	socket.onmessage = async event => {
		const message = JSON.parse(event.data);
		if (message.type === "records") appendRecords(message.records);
		else if (message.type === "resync") {
			try {
				await loadBootstrap();
			} catch (error) {
				setError(String(error));
			}
		} else if (message.type === "error") setError(message.message);
	};

	socket.onerror = () => setConnection("CONNECTION ERROR", "error");
	socket.onclose = () => {
		setConnection("DISCONNECTED", "error");
		scheduleReconnect();
	};
}

async function start() {
	try {
		await loadBootstrap();
		connectWebSocket();
	} catch (error) {
		setConnection("WAITING", "error");
		setError(String(error));
		scheduleReconnect();
	}
}

window.addEventListener("resize", () => {
	for (const chart of Object.values(charts)) chart.resize();
});

start();
