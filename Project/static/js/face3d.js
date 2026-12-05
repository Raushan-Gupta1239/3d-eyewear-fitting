
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

import {
    FilesetResolver,
    FaceLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/+esm";

const canvasContainer = document.getElementById("faceCanvas");
const status = document.getElementById("status");

let scene;
let camera;
let renderer;
let controls;
let faceLandmarker;

let faceGeometry;
let faceMesh;

const LANDMARK_COUNT = 478;

// ------------------------------------
// THREE.JS INITIALIZATION
// ------------------------------------

function initializeThreeJS() {

    scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf1f0eb);

    const width = canvasContainer.clientWidth || 600;
    const height = canvasContainer.clientHeight || 390;

    camera = new THREE.PerspectiveCamera(
        40,
        width / height,
        0.01,
        100
    );

    camera.position.set(0, 0, 3);

    renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false
    });

    renderer.setPixelRatio(
        Math.min(window.devicePixelRatio, 2)
    );

    renderer.setSize(width, height);

    canvasContainer.appendChild(renderer.domElement);

    controls = new OrbitControls(
        camera,
        renderer.domElement
    );

    controls.enableDamping = true;
    controls.enablePan = true;
    controls.minDistance = 1;
    controls.maxDistance = 7;

    // Create empty facial geometry.

    faceGeometry = new THREE.BufferGeometry();

    const positions = new Float32Array(
        LANDMARK_COUNT * 3
    );

    faceGeometry.setAttribute(
        "position",
        new THREE.BufferAttribute(positions, 3)
    );

    const material = new THREE.MeshBasicMaterial({
        color: 0x66745e,
        wireframe: true,
        side: THREE.DoubleSide
    });

    faceMesh = new THREE.Mesh(
        faceGeometry,
        material
    );

    scene.add(faceMesh);

    window.addEventListener("resize", resizeRenderer);

    animate();
}

// ------------------------------------
// RESIZE
// ------------------------------------

function resizeRenderer() {

    if (!renderer || !camera) return;

    const width = canvasContainer.clientWidth;
    const height = canvasContainer.clientHeight;

    if (!width || !height) return;

    camera.aspect = width / height;
    camera.updateProjectionMatrix();

    renderer.setSize(width, height);
}

// ------------------------------------
// CREATE TRIANGLE INDICES
// ------------------------------------

function createTriangleIndices(connections) {

    const adjacency = new Map();

    function addEdge(a, b) {

        if (!adjacency.has(a)) {
            adjacency.set(a, new Set());
        }

        if (!adjacency.has(b)) {
            adjacency.set(b, new Set());
        }

        adjacency.get(a).add(b);
        adjacency.get(b).add(a);
    }

    for (const connection of connections) {
        addEdge(connection.start, connection.end);
    }

    const triangles = [];

    for (const [a, neighbors] of adjacency) {

        for (const b of neighbors) {

            if (b <= a) continue;

            for (const c of neighbors) {

                if (c <= b) continue;

                if (adjacency.get(b)?.has(c)) {
                    triangles.push(a, b, c);
                }
            }
        }
    }

    return triangles;
}

let trianglesInitialized = false;

function ensureFaceTriangles() {
    if (trianglesInitialized) return;
    const triangles = createTriangleIndices(
        FaceLandmarker.FACE_LANDMARKS_TESSELATION
    );
    faceGeometry.setIndex(triangles);
    trianglesInitialized = true;
}

// ------------------------------------
// MEDIAPIPE INITIALIZATION
// ------------------------------------

async function initializeMediaPipe() {

    status.textContent = "Loading MediaPipe model...";

    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
    );

    faceLandmarker = await FaceLandmarker.createFromOptions(
        vision,
        {
            baseOptions: {
                modelAssetPath:
                    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",

                delegate: "CPU"
            },

            runningMode: "IMAGE",
            numFaces: 1,
            outputFaceBlendshapes: false,
            outputFacialTransformationMatrixes: false
        }
    );

    ensureFaceTriangles();
}

// ------------------------------------
// UPDATE 3D FACE GEOMETRY
// ------------------------------------

function updateFaceMesh(landmarks, aspectRatio = 1.333) {

    if (landmarks.length !== LANDMARK_COUNT) {
        throw new Error(
            `Expected ${LANDMARK_COUNT} landmarks, received ${landmarks.length}`
        );
    }

    const positionAttribute =
        faceGeometry.attributes.position;

    const positions = positionAttribute.array;

    for (let i = 0; i < landmarks.length; i++) {

        const point = landmarks[i];

        // Convert MediaPipe normalized coordinates into aspect-corrected Three.js coordinates.
        const x = (point.x - 0.5) * 2.2 * aspectRatio;
        const y = (0.5 - point.y) * 2.2;
        const z = -point.z * 2.2 * aspectRatio;

        positions[i * 3] = x;
        positions[i * 3 + 1] = y;
        positions[i * 3 + 2] = z;
    }

    positionAttribute.needsUpdate = true;

    faceGeometry.computeVertexNormals();
    faceGeometry.computeBoundingSphere();

    // Center the face geometry.
    const center = new THREE.Vector3();

    faceGeometry.boundingBox = new THREE.Box3()
        .setFromBufferAttribute(positionAttribute);

    faceGeometry.boundingBox.getCenter(center);

    faceMesh.position.set(-center.x, -center.y, -center.z);

    // Frame the camera cleanly around the face bounding sphere.
    const radius = Math.max(faceGeometry.boundingSphere?.radius || 0.6, 0.35);
    camera.position.set(0, 0, radius * 2.6);
    controls.target.set(0, 0, 0);
    controls.update();
}

// ------------------------------------
// LOAD CAPTURED IMAGE
// ------------------------------------

async function generate3DFace() {

    try {

        status.textContent = "Checking captured face geometry...";

        const lmResponse = await fetch("/api/face-landmarks?v=" + Date.now(), {
            cache: "no-store"
        });

        if (lmResponse.ok) {
            const payload = await lmResponse.json();
            if (!payload.image_exists) {
                faceMesh.visible = false;
                status.textContent =
                    "Capture or upload a face photo in Stage 01 to view 3D structure.";
                return;
            }

            if (Array.isArray(payload.landmarks) && payload.landmarks.length === LANDMARK_COUNT) {
                ensureFaceTriangles();
                faceMesh.visible = true;
                updateFaceMesh(payload.landmarks, payload.aspect_ratio || 1.333);
                status.textContent =
                    `3D face synchronized · ${payload.landmarks.length} landmarks`;
                return;
            }
        }

        status.textContent = "Loading captured face image...";

        const image = new Image();

        image.src =
            "/files/face_capture.jpg?v=" + Date.now();

        await image.decode();

        if (!faceLandmarker) {
            await initializeMediaPipe();
        }

        status.textContent = "Detecting facial landmarks...";

        const results = faceLandmarker.detect(image);

        if (
            !results.faceLandmarks ||
            results.faceLandmarks.length === 0
        ) {
            faceMesh.visible = false;
            status.textContent =
                "No face detected. Please capture your face again.";

            return;
        }

        const landmarks = results.faceLandmarks[0];
        const aspectRatio = (image.naturalWidth || 4) / (image.naturalHeight || 3);

        faceMesh.visible = true;
        updateFaceMesh(landmarks, aspectRatio);

        status.textContent =
            `3D face generated successfully · ${landmarks.length} landmarks`;

    } catch (error) {

        console.error("3D face generation error:", error);

        status.textContent =
            "Error: " + error.message;
    }
}

// ------------------------------------
// RENDER LOOP
// ------------------------------------

function animate() {

    requestAnimationFrame(animate);

    if (!renderer) return;

    controls.update();

    renderer.render(scene, camera);
}

// ------------------------------------
// START APPLICATION
// ------------------------------------

initializeThreeJS();
generate3DFace();
