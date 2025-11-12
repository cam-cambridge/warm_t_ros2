import {
  PoseLandmarker,
  FilesetResolver,
  DrawingUtils
} from "https://cdn.skypack.dev/@mediapipe/tasks-vision@0.10.21";

const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const envRender = document.getElementById('env-render');
const resetButton = document.getElementById('reset-env');
const toggleWebcamButton = document.getElementById('toggle-webcam');
const toggleServerClientInferenceButton = document.getElementById('toggle-server-client-inference');
const inferenceLatencyDisplay = document.getElementById('inference-latency');
const e2eLatencyDisplay = document.getElementById('e2e-latency');
const transmissionDelayDisplay = document.getElementById('transmission-delay');
const jpegEncodeTimeDisplay = document.getElementById('jpeg-encode-time');
const leftPoseDisplay = document.getElementById('left-pos');
const rightPoseDisplay = document.getElementById('right-pos');
const applySettingsButton = document.getElementById('apply-settings');
const envSelect = document.getElementById('env-select');
const controllerSelect = document.getElementById('controller-select');

let isOverlayVisible = true;
let poseLandmarker = undefined;

// Before we can use PoseLandmarker class we must wait for it to finish
// loading. Machine Learning models can be large and take a moment to
// get everything needed to run.
const createPoseLandmarker = async () => {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
  );
  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task`,
      delegate: "GPU"
    },
    runningMode: "IMAGE", // Set to IMAGE for initial loading
    numPoses: 2
  });
};
createPoseLandmarker();

// Access the webcam
async function startWebcam() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });

    // Start processing frames
    processFrames();
  } catch (err) {
    console.error('Error accessing webcam:', err);
  }
}

// Send frames to the server and overlay points
async function processFrames() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: true });
  const videoTrack = stream.getVideoTracks()[0];
  const imageCapture = new ImageCapture(videoTrack);

  while (true) {
    try {
      // Capture a frame from the webcam
      const bitmap = await imageCapture.grabFrame();

      let landmarks = null; // Reset landmarks for each frame
      if (toggleServerClientInferenceButton.textContent === 'Server Inference') {
        // Process the frame server-side
        landmarks = await processFramesServerSide(bitmap);
      } else {
        // Process the frame client-side
        landmarks = await processFramesClientSide(bitmap);
      }

      // Draw the flipped bitmap onto the canvas
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      ctx.save();
      ctx.scale(-1, 1);
      ctx.translate(-canvas.width, 0);
      ctx.drawImage(bitmap, 0, 0);
      ctx.restore();
      overlayPoints(landmarks);

      // Post landmarks to the server
      if (landmarks && landmarks.length > 0 && toggleStepButton.textContent === 'Stop Step') {
        sendLandmarksToBackend(landmarks);
      }
    } catch (err) {
      console.error('Error processing frame:', err);
    }
    // Wait for a short interval before processing the next frame
    await new Promise(resolve => setTimeout(resolve, 0));
  }
}

function updateLatencyDisplay(inferenceTime, transmissionDelay, jpegEncodeTime) {
  const e2eLatency = inferenceTime + transmissionDelay + jpegEncodeTime;
  inferenceLatencyDisplay.textContent = `Inference Latency: ${inferenceTime.toFixed(2)} ms`;
  e2eLatencyDisplay.textContent = `E2E Latency: ${e2eLatency.toFixed(2)} ms`;
  transmissionDelayDisplay.textContent = `Transmission Delay: ${transmissionDelay.toFixed(2)} ms`;
  jpegEncodeTimeDisplay.textContent = `JPEG Encode Time: ${jpegEncodeTime.toFixed(2)} ms`;
}

async function processFramesServerSide(bitmap) {
  const serverUrl = 'http://localhost:8000/process-frame/';
  const jpegEncodeStart = performance.now(); // Start time for latency measurement

  // Resize the bitmap to half its size
  const resizedBitmap = await createImageBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, {
    resizeWidth: bitmap.width / 2,
    resizeHeight: bitmap.height / 2,
    resizeQuality: 'high'
  });

  // Convert the bitmap directly to a Blob in JPEG format
  const blob = await new Promise(resolve => {
    const offscreenCanvas = new OffscreenCanvas(resizedBitmap.width, resizedBitmap.height);
    const offscreenCtx = offscreenCanvas.getContext('2d');
    offscreenCtx.drawImage(resizedBitmap, 0, 0);
    offscreenCanvas.convertToBlob({ type: 'image/jpeg' }).then(resolve);
  });

  const jpegEncodeTime = performance.now() - jpegEncodeStart; // Measure JPEG encoding time
  const postStart = performance.now(); // Start time for latency measurement

  // Send the frame to the server
  const formData = new FormData();
  formData.append('file', blob, 'frame.jpg');

  const response = await fetch(serverUrl, {
    method: 'POST',
    body: formData
  });

  const postResponseTime = performance.now() - postStart; // End time for latency measurement

  if (response.ok) {
    const data = await response.json();

    // Update the latency display
    const inferenceTime = data.inference_time * 1000; // Convert seconds to milliseconds
    const transmissionDelay = postResponseTime - inferenceTime; // Calculate transmission delay
    updateLatencyDisplay(inferenceTime, transmissionDelay, jpegEncodeTime);

    // Return the landmarks from the server response
    return data.landmarks;
  } else {
    console.error('Server error:', response.statusText);
  }

  return null;
}

async function processFramesClientSide(bitmap) {
  if (!poseLandmarker) {
    console.log("Wait! poseLandmaker not loaded yet.");
    return;
  }

  const inferenceStart = performance.now(); // Start time for latency measurement
  const result = poseLandmarker.detect(bitmap);
  const inferenceTime = performance.now() - inferenceStart; // Measure inference time

  updateLatencyDisplay(inferenceTime, 0, 0);

  return result.landmarks[0];
}

// Overlay 2D points on the canvas
function overlayPoints(landmarks) {
  // Flip the canvas horizontally
  ctx.save();
  ctx.scale(-1, 1);
  ctx.translate(-canvas.width, 0);

  if (landmarks && landmarks.length > 0) {
    ctx.fillStyle = 'red';
    landmarks.forEach(point => {
      const x = point.x * canvas.width;
      const y = point.y * canvas.height;
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, 2 * Math.PI);
      ctx.fill();
    });
  }

  // Draw the flipped frame already on the canvas
  ctx.restore();
}

// Fetch and display the environment render
async function fetchEnvRender() {
  const envUrl = 'http://localhost:8000/stream-env/';

  while (true) {
    try {
      envRender.src = envUrl + '?t=' + new Date().getTime(); // Prevent caching
    } catch (err) {
      console.error('Error fetching environment render:', err);
    }

    // Wait for a short interval before fetching the next frame
    await new Promise(resolve => setTimeout(resolve, 100));
  }
}

// Add event listener to reset the environment
resetButton.addEventListener('click', async () => {
  const resetUrl = 'http://localhost:8000/reset-env/';

  try {
    const response = await fetch(resetUrl, { method: 'POST' });

    if (response.ok) {
      console.log('Environment reset successfully');
    } else {
      console.error('Failed to reset environment:', response.statusText);
    }
  } catch (err) {
    console.error('Error resetting environment:', err);
  }
});

// Add event listener to toggle the webcam view
toggleWebcamButton.addEventListener('click', () => {
  isOverlayVisible = !isOverlayVisible;
  canvas.style.display = isOverlayVisible ? 'block' : 'none';
  toggleWebcamButton.textContent = isOverlayVisible ? 'Turn Off Webcam' : 'Turn On Webcam';
});

toggleServerClientInferenceButton.addEventListener('click', () => {
  const isServerInference = toggleServerClientInferenceButton.textContent === 'Server Inference';
  toggleServerClientInferenceButton.textContent = isServerInference ? 'Client Inference' : 'Server Inference';
});

// Start the webcam
startWebcam();

// Start fetching the environment render
fetchEnvRender();

async function sendLandmarksToBackend(landmarks) {
  const backendUrl = 'http://localhost:8000/landmark_array/';

  try {
    const response = await fetch(backendUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ landmarks })
    });

    if (response.ok) {
      console.log('Landmarks sent successfully');
      const data = await response.json();
      let left_pos = data.left_pos;
      let right_pos = data.right_pos;
      leftPoseDisplay.textContent = `Left Pos: ${parseFloat(left_pos[0]).toFixed(3)}, ${parseFloat(left_pos[1]).toFixed(3)}, ${parseFloat(left_pos[2]).toFixed(3)}`;
      rightPoseDisplay.textContent = `Right Pos: ${parseFloat(right_pos[0]).toFixed(3)}, ${parseFloat(right_pos[1]).toFixed(3)}, ${parseFloat(right_pos[2]).toFixed(3)}`;
    } else {
      console.error('Failed to send landmarks:', response.statusText);
    }
  } catch (err) {
    console.error('Error sending landmarks to backend:', err);
  }
}

const toggleStepButton = document.getElementById('toggle-step');
toggleStepButton.addEventListener('click', async () => {
  const isStepActive = toggleStepButton.textContent === 'Start Step';
  toggleStepButton.textContent = isStepActive ? 'Stop Step' : 'Start Step';

  if (isStepActive) {
    try {
      const response = await fetch('http://localhost:8000/start-step/', {
        method: 'GET',
      });

      if (response.ok) {
        const data = await response.json();
        console.log('Step tracking started:', data.message);
      } else {
        console.error('Failed to start step tracking:', response.statusText);
      }
    } catch (err) {
      console.error('Error calling start-step endpoint:', err);
    }
  }

});

const deltaGainSlider = document.getElementById('delta-gain-slider');
const deltaGainValueDisplay = document.getElementById('delta-gain-value');


async function setGain(input_event) {
  const newGain = input_event.target.value;
  deltaGainValueDisplay.textContent = `Current Delta Gain: ${newGain}`;

  try {
    const response = await fetch(`http://localhost:8000/delta-gain/${newGain}`, {
      method: 'PUT',
    });

    if (response.ok) {
      const data = await response.json();
      console.log('Delta Gain Updated:', data);
    } else {
      console.error('Failed to update delta gain:', response.statusText);
    }
  } catch (err) {
    console.error('Error updating delta gain:', err);
  }
}

deltaGainSlider.addEventListener('input', setGain);

// Fetch supported environments and controllers from the backend
async function fetchSupportedEnvs() {
  try {
    const response = await fetch('http://localhost:8000/supported-envs/');
    if (response.ok) {
      const data = await response.json();
      populateDropdowns(data.supported_envs);
    } else {
      console.error('Failed to fetch supported environments:', response.statusText);
    }
  } catch (err) {
    console.error('Error fetching supported environments:', err);
  }
}


// Populate the dropdown menus with the fetched data
function populateDropdowns(supportedEnvs) {
  // Clear existing options in the dropdowns
  envSelect.innerHTML = '';
  controllerSelect.innerHTML = '';

  supportedEnvs.forEach(([envName, controlMode]) => {
    // Add environment option
    const envOption = document.createElement('option');
    envOption.value = envName;
    envOption.textContent = envName;
    envSelect.appendChild(envOption);

    // Add controller option
    const controllerOption = document.createElement('option');
    controllerOption.value = controlMode;
    controllerOption.textContent = controlMode;
    controllerSelect.appendChild(controllerOption);
  });
}


// Apply the selected environment and controller
applySettingsButton.addEventListener('click', async () => {
  const selectedEnv = envSelect.value;
  const selectedController = controllerSelect.value;

  try {
    const response = await fetch('http://localhost:8000/create-env/', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        env_name: selectedEnv,
        control_mode: selectedController,
      }),
    });

    if (response.ok) {
      const data = await response.json();
      console.log('Environment and controller updated:', data);

      showNotification(`Environment: ${selectedEnv}, Controller: ${selectedController} applied successfully!`);
    } else {
      console.error('Failed to update environment and controller:', response.statusText);
    }
  } catch (err) {
    console.error('Error updating environment and controller:', err);
  }
});


document.addEventListener('DOMContentLoaded', async () => {
  // Load settings from local storage
  const savedGain = localStorage.getItem('deltaGain');
  const savedEnv = localStorage.getItem('envName');
  const savedController = localStorage.getItem('controllerName');

  // Set slider value
  if (savedGain !== null) {
    deltaGainSlider.value = savedGain;
    deltaGainValueDisplay.textContent = `Current Delta Gain: ${savedGain}`;
  } else {
    const defaultGain = 1; // Default value for the gain slider
    deltaGainSlider.value = defaultGain;
    deltaGainValueDisplay.textContent = `Current Delta Gain: ${defaultGain}`;

    // Call the server endpoint to set the default gain
    try {
      const response = await fetch(`http://localhost:8000/delta-gain/${defaultGain}`, {
        method: 'PUT',
      });

      if (response.ok) {
        const data = await response.json();
        console.log('Default Delta Gain Set:', data);
      } else {
        console.error('Failed to set default delta gain:', response.statusText);
      }
    } catch (err) {
      console.error('Error setting default delta gain:', err);
    }
  }

  // Fetch and populate the dropdowns
  await fetchSupportedEnvs();

  // Validate and set environment dropdown value
  let isEnvValid = false;
  if (savedEnv !== null) {
    isEnvValid = Array.from(envSelect.options).some(option => option.value === savedEnv);
    if (isEnvValid) {
      envSelect.value = savedEnv;
    } else {
      console.warn(`Saved environment "${savedEnv}" is not valid.`);
    }
  }

  // Validate and set controller dropdown value
  let isControllerValid = false;
  if (savedController !== null) {
    isControllerValid = Array.from(controllerSelect.options).some(option => option.value === savedController);
    if (isControllerValid) {
      controllerSelect.value = savedController;
    } else {
      console.warn(`Saved controller "${savedController}" is not valid.`);
    }
  }

  if (isEnvValid && isControllerValid) {
    // If both saved values are valid, apply them
    applySettingsButton.click();
  }

  // Save settings to local storage on change
  deltaGainSlider.addEventListener('input', (event) => {
    const newGain = event.target.value;
    deltaGainValueDisplay.textContent = `Current Delta Gain: ${newGain}`;
    localStorage.setItem('deltaGain', newGain);
  });

  applySettingsButton.addEventListener('click', () => {
    const selectedEnv = envSelect.value;
    const selectedController = controllerSelect.value;
    localStorage.setItem('envName', selectedEnv);
    localStorage.setItem('controllerName', selectedController);
    showNotification(`Settings applied: Environment - ${selectedEnv}, Controller - ${selectedController}`);
  });
});

function showNotification(message) {
  // Check if a notification element already exists
  let notification = document.getElementById('notification');

  if (!notification) {
    // Create the notification element if it doesn't exist
    notification = document.createElement('div');
    notification.id = 'notification';
    document.body.appendChild(notification);
  }

  // Set the message and show the notification
  notification.textContent = message;
  notification.classList.add('show');

  // Hide the notification after 3 seconds
  setTimeout(() => {
    notification.classList.remove('show');
  }, 3000);
}
