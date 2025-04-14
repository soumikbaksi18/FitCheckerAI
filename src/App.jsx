import React, { useState, useEffect, useRef } from 'react';
import * as tf from '@tensorflow/tfjs';
// Make sure these packages are installed:
// npm install @tensorflow/tfjs @tensorflow-models/pose-detection
import * as poseDetection from '@tensorflow-models/pose-detection';
import './App.css';

const EXERCISE_OPTIONS = ['Bicep Curls', 'Pullups', 'Squats', 'Push-ups'];

const App = () => {
  const [count, setCount] = useState(0);
  const [isCounting, setIsCounting] = useState(false);
  const [selectedExercise, setSelectedExercise] = useState('Bicep Curls');
  const [model, setModel] = useState(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [isModelLoaded, setIsModelLoaded] = useState(false);
  
  // For bicep curl detection
  const [armPosition, setArmPosition] = useState('down');
  const [lastCountTime, setLastCountTime] = useState(0);

  // Initialize TensorFlow.js and Pose Detection Model
  useEffect(() => {
    const loadModel = async () => {
      try {
        await tf.ready(); // Ensure TensorFlow is ready
        
        // Use MoveNet for better accuracy
        const detectorConfig = {
          modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING
        };
        const poseModel = await poseDetection.createDetector(
          poseDetection.SupportedModels.MoveNet, 
          detectorConfig
        );
        
        setModel(poseModel);
        setIsModelLoaded(true);
        console.log('Model loaded successfully');
      } catch (error) {
        console.error('Error loading model:', error);
      }
    };
    
    loadModel();

    // Set up video stream
    const setupCamera = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480 }
        });
        
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          
          // Wait for video to be loaded
          videoRef.current.onloadedmetadata = () => {
            // Set canvas dimensions to match video
            if (canvasRef.current) {
              canvasRef.current.width = videoRef.current.videoWidth;
              canvasRef.current.height = videoRef.current.videoHeight;
            }
          };
        }
      } catch (error) {
        console.error('Error accessing camera:', error);
      }
    };
    
    setupCamera();
    
    // Cleanup
    return () => {
      if (videoRef.current && videoRef.current.srcObject) {
        videoRef.current.srcObject.getTracks().forEach(track => track.stop());
      }
    };
  }, []);

  // Start and stop counting
  const startCounting = () => {
    if (isModelLoaded) {
      setIsCounting(true);
      detectPose();
    } else {
      console.log('Model not loaded yet');
    }
  };

  const stopCounting = () => {
    setIsCounting(false);
    setCount(0);  // Reset the count
    setArmPosition('down');
  };

  const detectPose = async () => {
    if (!isCounting || !model || !videoRef.current || !canvasRef.current) {
      if (isCounting) requestAnimationFrame(detectPose);
      return;
    }

    try {
      // Make sure video is ready
      if (videoRef.current.readyState < 2) {
        requestAnimationFrame(detectPose);
        return;
      }

      const poses = await model.estimatePoses(videoRef.current);
      
      const ctx = canvasRef.current.getContext('2d');
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);

      // Mirror the canvas to match the video
      ctx.save();
      ctx.scale(-1, 1);
      ctx.translate(-canvasRef.current.width, 0);
      ctx.drawImage(videoRef.current, 0, 0);
      ctx.restore();
      
      if (poses && poses.length > 0) {
        const pose = poses[0]; // Get the first detected person
        
        // Draw keypoints
        if (pose.keypoints) {
          pose.keypoints.forEach(point => {
            if (point.score > 0.3) { // Only draw points with good confidence
              ctx.beginPath();
              ctx.arc(point.x, point.y, 5, 0, 2 * Math.PI);
              ctx.fillStyle = 'red';
              ctx.fill();
              
              // Draw keypoint name
              ctx.fillStyle = 'white';
              ctx.font = '12px Arial';
              ctx.fillText(point.name, point.x + 10, point.y);
            }
          });
          
          // Draw connections between keypoints (skeleton)
          drawSkeleton(ctx, pose.keypoints);
        }
        
        // Exercise detection logic
        if (selectedExercise === 'Bicep Curls') {
          detectBicepCurl(pose.keypoints);
        }
        // Add logic for other exercises here
      }
    } catch (error) {
      console.error('Error in pose detection:', error);
    }

    // Continue detecting poses if counting is still active
    if (isCounting) {
      requestAnimationFrame(detectPose);
    }
  };
  
  const drawSkeleton = (ctx, keypoints) => {
    // Define connections (pairs of keypoints to connect)
    const connections = [
      ['left_shoulder', 'left_elbow'],
      ['left_elbow', 'left_wrist'],
      ['right_shoulder', 'right_elbow'],
      ['right_elbow', 'right_wrist'],
      ['left_shoulder', 'right_shoulder'],
      ['left_shoulder', 'left_hip'],
      ['right_shoulder', 'right_hip'],
      ['left_hip', 'right_hip'],
      ['left_hip', 'left_knee'],
      ['right_hip', 'right_knee'],
      ['left_knee', 'left_ankle'],
      ['right_knee', 'right_ankle']
    ];
    
    // Draw each connection
    connections.forEach(([startPoint, endPoint]) => {
      const start = keypoints.find(kp => kp.name === startPoint);
      const end = keypoints.find(kp => kp.name === endPoint);
      
      if (start && end && start.score > 0.3 && end.score > 0.3) {
        ctx.beginPath();
        ctx.moveTo(start.x, start.y);
        ctx.lineTo(end.x, end.y);
        ctx.lineWidth = 4; // Thicker lines
        ctx.strokeStyle = '#00ffff'; // Cyan/teal color like in the image
        ctx.stroke();
      }
    });
  };
  
  const detectBicepCurl = (keypoints) => {
    // Find the keypoints we need for bicep curl detection
    const leftShoulder = keypoints.find(kp => kp.name === 'left_shoulder');
    const leftElbow = keypoints.find(kp => kp.name === 'left_elbow');
    const leftWrist = keypoints.find(kp => kp.name === 'left_wrist');
    
    const rightShoulder = keypoints.find(kp => kp.name === 'right_shoulder');
    const rightElbow = keypoints.find(kp => kp.name === 'right_elbow');
    const rightWrist = keypoints.find(kp => kp.name === 'right_wrist');
    
    // Debug keypoints
    console.log('Left arm keypoints:', 
      leftShoulder && leftShoulder.score, 
      leftElbow && leftElbow.score, 
      leftWrist && leftWrist.score);
    console.log('Right arm keypoints:', 
      rightShoulder && rightShoulder.score, 
      rightElbow && rightElbow.score, 
      rightWrist && rightWrist.score);
    
    // Check if we have all required keypoints with good confidence
    if (leftShoulder && leftElbow && leftWrist && 
        leftShoulder.score > 0.3 && leftElbow.score > 0.3 && leftWrist.score > 0.3) {
      
      // Calculate the angle between shoulder, elbow, and wrist (left arm)
      const angle = calculateAngle(
        leftShoulder.x, leftShoulder.y,
        leftElbow.x, leftElbow.y,
        leftWrist.x, leftWrist.y
      );
      
      console.log('Left arm angle:', angle.toFixed(1));
      
      // Detect bicep curl based on angle
      detectArmCurl(angle, 'left');
      
    } 
    
    // Check right arm separately to allow for both arms to be detected
    if (rightShoulder && rightElbow && rightWrist && 
        rightShoulder.score > 0.3 && rightElbow.score > 0.3 && rightWrist.score > 0.3) {
      
      // Calculate the angle between shoulder, elbow, and wrist (right arm)
      const angle = calculateAngle(
        rightShoulder.x, rightShoulder.y,
        rightElbow.x, rightElbow.y,
        rightWrist.x, rightWrist.y
      );
      
      console.log('Right arm angle:', angle.toFixed(1));
      
      // Detect bicep curl based on angle
      detectArmCurl(angle, 'right');
    }
  };
  
  const calculateAngle = (x1, y1, x2, y2, x3, y3) => {
    // Calculate two vectors from the three points
    const vec1 = { x: x1 - x2, y: y1 - y2 };
    const vec2 = { x: x3 - x2, y: y3 - y2 };
    
    // Calculate dot product
    const dotProduct = vec1.x * vec2.x + vec1.y * vec2.y;
    
    // Calculate magnitudes
    const mag1 = Math.sqrt(vec1.x * vec1.x + vec1.y * vec1.y);
    const mag2 = Math.sqrt(vec2.x * vec2.x + vec2.y * vec2.y);
    
    // Calculate angle in radians and convert to degrees
    const angleRad = Math.acos(dotProduct / (mag1 * mag2));
    return angleRad * (180 / Math.PI);
  };
  
  const detectArmCurl = (angle, arm) => {
    const now = Date.now();
    const timeSinceLastCount = now - lastCountTime;
    
    // Add debounce to prevent counting too quickly
    if (timeSinceLastCount < 800) {
      return;
    }
    
    // Logic for bicep curl detection using angle thresholds
    // Based on the image, we need to adjust the thresholds
    if (armPosition === 'down' && angle < 90) {
      // Arm is now up (curl completed)
      setArmPosition('up');
      setCount(prevCount => prevCount + 1);
      setLastCountTime(now);
      console.log(`${arm} arm curl detected!`);
    } else if (armPosition === 'up' && angle > 110) {
      // Arm is now down (ready for next curl)
      setArmPosition('down');
    }
    
    // Display the current angle on canvas for debugging
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      ctx.font = '24px Arial';
      ctx.fillStyle = 'white';
      ctx.fillText(`${arm} angle: ${angle.toFixed(1)}°`, 20, arm === 'left' ? 30 : 60);
      ctx.fillText(`Arm position: ${armPosition}`, 20, 90);
      ctx.fillText(`Count: ${count}`, 20, 120);
    }
  };

  return (
    <div className="app">
      <div className="controls">
        <h1>Exercise Tracker</h1>
        <div>
          <label>Select Exercise: </label>
          <select
            value={selectedExercise}
            onChange={(e) => setSelectedExercise(e.target.value)}
          >
            {EXERCISE_OPTIONS.map(exercise => (
              <option key={exercise} value={exercise}>{exercise}</option>
            ))}
          </select>
        </div>
        <div>
          <h2>Exercise Count: {count}</h2>
          <p>Model Status: {isModelLoaded ? 'Loaded' : 'Loading...'}</p>
          {selectedExercise === 'Bicep Curls' && (
            <p>Arm Position: {armPosition}</p>
          )}
        </div>
        <div className="buttons">
          <button onClick={startCounting} disabled={isCounting || !isModelLoaded}>
            Start Count
          </button>
          <button onClick={stopCounting} disabled={!isCounting}>
            Stop Count
          </button>
        </div>
      </div>

      <div className="video-container" style={{ position: 'relative' }}>
        <video 
          ref={videoRef} 
          autoPlay 
          playsInline 
          style={{ 
            width: '640px', 
            height: '480px',
            transform: 'scaleX(-1)' // Mirror the video
          }} 
        />
        <canvas
          ref={canvasRef}
          style={{ 
            position: 'absolute', 
            top: 0, 
            left: 0,
            width: '640px',
            height: '480px'
          }}
        />
      </div>
    </div>
  );
};

export default App;