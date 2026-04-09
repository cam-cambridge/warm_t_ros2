const videoElement = document.getElementById('video');
const canvasElement = document.getElementById('canvas');
const canvasCtx = canvasElement.getContext('2d');
const distanceEl = document.getElementById('distance');

let lastSent = 0;
const SEND_INTERVAL_MS = 200; // throttle POSTs

function sendDistanceToServer(distance, indexLandmark, thumbLandmark) {
    // We'll POST to /finger_distance/ with a single landmark where z holds the distance
    const payload = {
        landmarks: [
            { x: indexLandmark.x, y: indexLandmark.y, z: distance },
            { x: thumbLandmark.x, y: thumbLandmark.y, z: 0.0 }
        ]
    };

    fetch('/finger_distance/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    }).catch((err) => {
        console.warn('Failed to send distance to server', err);
    });
}

function calcDistance(a, b) {
    const dx = a.x - b.x;
    const dy = a.y - b.y;
    const dz = (a.z || 0) - (b.z || 0);
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

const hands = new Hands({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
});

hands.setOptions({
    maxNumHands: 1,
    modelComplexity: 1,
    minDetectionConfidence: 0.7,
    minTrackingConfidence: 0.5
});

hands.onResults((results) => {
    // set canvas to match video
    canvasElement.width = videoElement.videoWidth;
    canvasElement.height = videoElement.videoHeight;

    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    // draw the camera image
    if (results.image) {
        canvasCtx.drawImage(results.image, 0, 0, canvasElement.width, canvasElement.height);
    }

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        const landmarks = results.multiHandLandmarks[0];
        // draw landmarks
        drawConnectors(canvasCtx, landmarks, HAND_CONNECTIONS, { color: '#00FF00', lineWidth: 2 });
        drawLandmarks(canvasCtx, landmarks, { color: '#FF0000', lineWidth: 1 });

        const indexTip = landmarks[8];
        const thumbTip = landmarks[4];
        const distance = calcDistance(indexTip, thumbTip);

        // display a scaled distance (approx normalized units)
        distanceEl.textContent = distance.toFixed(3);

        const now = performance.now();
        if (now - lastSent > SEND_INTERVAL_MS) {
            lastSent = now;
            sendDistanceToServer(distance, indexTip, thumbTip);
        }
    } else {
        distanceEl.textContent = '—';
    }

    canvasCtx.restore();
});

const camera = new Camera(videoElement, {
    onFrame: async () => {
        await hands.send({ image: videoElement });
    },
    width: 640,
    height: 480
});

camera.start();
