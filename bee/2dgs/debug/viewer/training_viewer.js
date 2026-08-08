import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Pane } from "tweakpane";

const bootstrap = await fetch("/api/bootstrap").then(response => response.json());
const live = { ...bootstrap };
const viewport = document.getElementById("viewport");
const frame = document.getElementById("frame");
const status = document.getElementById("status");
const debug = { showFrustum: false, renderMode: "rgb" };

const camera = new THREE.PerspectiveCamera(bootstrap.fov_y_deg, bootstrap.width / bootstrap.height, 0.01, 1000.0);
camera.position.fromArray(bootstrap.eye);
camera.up.fromArray(bootstrap.world_up).normalize();

const controls = new OrbitControls(camera, viewport);
controls.target.fromArray(bootstrap.target);
controls.enableDamping = false;
controls.update();

const initialEye = camera.position.clone();
const initialTarget = controls.target.clone();
const initialUp = camera.up.clone();
const protocol = location.protocol === "https:" ? "wss" : "ws";
const socket = new WebSocket(`${protocol}://${location.host}/ws/render`);
socket.binaryType = "arraybuffer";

let frameUrl = null;
let nextFrameMetadata = null;
let cameraSendScheduled = false;

function statusText(extra = "") {
	const viewerState = live.viewer_rendering ? "Running" : "Paused";
	const source = live.mode === "training" ? `iter ${live.step}` : `checkpoint ${live.step}`;
	return `${live.mode.toUpperCase()} | ${source} | ${live.n_gaussians} Gaussians | SH ${live.sh_degree}/${live.max_sh_degree}\n${live.checkpoint} | ${debug.renderMode} | Viewer: ${viewerState} | R: reset${extra}`;
}

function sendCameraStateNow() {
	if (socket.readyState !== WebSocket.OPEN) return;
	socket.send(JSON.stringify({
		eye: camera.position.toArray(), target: controls.target.toArray(), up: camera.up.toArray(),
		width: bootstrap.width, height: bootstrap.height, fov_y_deg: camera.fov,
		debug: { show_frustum: debug.showFrustum, render_mode: debug.renderMode }
	}));
}

function scheduleCameraStateSend() {
	if (cameraSendScheduled) return;
	cameraSendScheduled = true;
	requestAnimationFrame(() => {
		cameraSendScheduled = false;
		sendCameraStateNow();
	});
}

async function post(path) {
	const response = await fetch(path, { method: "POST" });
	if (!response.ok) throw new Error(`HTTP ${response.status}`);
	return response.json();
}

const pane = new Pane({ title: "2DGS Viewer" });
const renderFolder = pane.addFolder({ title: "Render" });
renderFolder.addBinding(debug, "renderMode", { label: "Mode", options: { RGB: "rgb", Depth: "depth", Normal: "normal" } });
renderFolder.addBinding(debug, "showFrustum", { label: "Frustum" });

const viewerFolder = pane.addFolder({ title: "Viewer" });
let viewerButton = null;
function rebuildViewerButton() {
	if (viewerButton !== null) viewerButton.dispose();
	viewerButton = viewerFolder.addButton({ title: live.viewer_rendering ? "Stop Viewer" : "Start Viewer" });
	viewerButton.on("click", async () => {
		try {
			const result = await post(live.viewer_rendering ? "/api/viewer/pause" : "/api/viewer/resume");
			live.viewer_rendering = result.viewer_rendering;
			rebuildViewerButton();
			status.textContent = statusText();
		} catch (error) {
			console.error(error);
		}
	});
}
rebuildViewerButton();

if (live.mode === "training") {
	const trainingFolder = pane.addFolder({ title: "Training" });
	const startTrainingButton = trainingFolder.addButton({ title: live.training_started ? "Training Started" : "Start Training" });
	startTrainingButton.disabled = Boolean(live.training_started);
	startTrainingButton.on("click", async () => {
		try {
			const result = await post("/api/start-training");
			live.training_started = result.training_started;
			startTrainingButton.disabled = Boolean(result.training_started);
		} catch (error) {
			console.error(error);
		}
	});
}

controls.addEventListener("change", scheduleCameraStateSend);
pane.on("change", () => {
	status.textContent = statusText();
	sendCameraStateNow();
});

function moveCamera(forwardAmount, rightAmount, upAmount = 0) {
	const forward = new THREE.Vector3();
	camera.getWorldDirection(forward);
	const right = new THREE.Vector3().crossVectors(forward, camera.up).normalize();
	const delta = new THREE.Vector3();
	delta.addScaledVector(forward, forwardAmount);
	delta.addScaledVector(right, rightAmount);
	delta.addScaledVector(camera.up, upAmount);
	camera.position.add(delta);
	controls.target.add(delta);
	controls.update();
	scheduleCameraStateSend();
}

function orbitCamera(yawAmount, pitchAmount, rollAmount) {
	const target = controls.target;
	const offset = camera.position.clone().sub(target);
	if (yawAmount !== 0) offset.applyAxisAngle(camera.up, yawAmount);
	if (pitchAmount !== 0) {
		const forward = target.clone().sub(camera.position).normalize();
		const right = new THREE.Vector3().crossVectors(forward, camera.up).normalize();
		offset.applyAxisAngle(right, pitchAmount);
	}
	if (rollAmount !== 0) {
		const forward = target.clone().sub(camera.position).normalize();
		camera.up.applyAxisAngle(forward, rollAmount).normalize();
	}
	camera.position.copy(target).add(offset);
	camera.lookAt(target);
	controls.update();
	scheduleCameraStateSend();
}

window.addEventListener("keydown", event => {
	const handled = ["KeyW", "KeyS", "KeyA", "KeyD", "KeyQ", "KeyE", "KeyI", "KeyJ", "KeyK", "KeyL", "KeyU", "KeyO", "KeyR"];
	if (!handled.includes(event.code)) return;
	event.preventDefault();
	const speed = event.shiftKey ? 0.5 : 0.15;
	const rotateSpeed = event.shiftKey ? 0.12 : 0.04;
	switch (event.code) {
		case "KeyW": moveCamera(speed, 0); break;
		case "KeyS": moveCamera(-speed, 0); break;
		case "KeyA": moveCamera(0, -speed); break;
		case "KeyD": moveCamera(0, speed); break;
		case "KeyQ": moveCamera(0, 0, speed); break;
		case "KeyE": moveCamera(0, 0, -speed); break;
		case "KeyJ": orbitCamera(rotateSpeed, 0, 0); break;
		case "KeyL": orbitCamera(-rotateSpeed, 0, 0); break;
		case "KeyI": orbitCamera(0, rotateSpeed, 0); break;
		case "KeyK": orbitCamera(0, -rotateSpeed, 0); break;
		case "KeyU": orbitCamera(0, 0, rotateSpeed); break;
		case "KeyO": orbitCamera(0, 0, -rotateSpeed); break;
		case "KeyR":
			camera.position.copy(initialEye);
			controls.target.copy(initialTarget);
			camera.up.copy(initialUp);
			controls.update();
			sendCameraStateNow();
			break;
	}
});

socket.onopen = () => {
	status.textContent = statusText();
	sendCameraStateNow();
};

socket.onmessage = event => {
	if (typeof event.data === "string") {
		const message = JSON.parse(event.data);
		if (message.type === "frame_metadata") {
			nextFrameMetadata = message;
			live.step = message.step;
			live.n_gaussians = message.n_gaussians;
			live.sh_degree = message.sh_degree;
			live.max_sh_degree = message.max_sh_degree;
		}
		return;
	}

	const jpegBlob = new Blob([event.data], { type: "image/jpeg" });
	if (frameUrl !== null) URL.revokeObjectURL(frameUrl);
	frameUrl = URL.createObjectURL(jpegBlob);
	frame.src = frameUrl;
	const renderMs = nextFrameMetadata?.render_ms;
	const extra = Number.isFinite(renderMs) ? ` | ${renderMs.toFixed(1)} ms` : "";
	nextFrameMetadata = null;
	status.textContent = statusText(extra);
};

socket.onerror = event => {
	console.error("WebSocket error", event);
	status.textContent = "WebSocket error";
};

socket.onclose = event => {
	status.textContent = `Connection closed\ncode: ${event.code}\nreason: ${event.reason || "(none)"}`;
};
