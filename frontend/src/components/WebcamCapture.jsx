import { useRef, useState, useEffect } from "react";

export default function WebcamCapture({ onCapture, disabled }) {
  const preview = useRef(null);
  const stream = useRef(null);
  const recorder = useRef(null);
  const timer = useRef(null);
  const [recording, setRecording] = useState(false);
  const [error, setError] = useState("");
  const [ready, setReady] = useState(false);

  useEffect(() => {
    return () => {
      clearTimeout(timer.current);
      stream.current?.getTracks().forEach(t => t.stop());
    };
  }, []);

  async function start() {
    setError("");
    setReady(false);

    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: "user", frameRate: { ideal: 30, max: 30 }
        },
        audio: false
      });

      stream.current = media;
      preview.current.srcObject = media;
      await preview.current.play();

      const chunks = [];

      const mime = [
        "video/mp4",
        "video/webm;codecs=vp8",
        "video/webm"
      ].find(type => MediaRecorder.isTypeSupported(type));

      const capture = mime
        ? new MediaRecorder(media, { mimeType: mime })
        : new MediaRecorder(media);

      recorder.current = capture;

      capture.ondataavailable = event => {
        if (event.data.size > 0) {
          chunks.push(event.data);
        }
      };

      capture.onstop = () => {
        const type = capture.mimeType || "video/webm";
        const extension = type.includes("mp4") ? "mp4" : "webm";

        const file = new File(
          chunks,
          `webcam.${extension}`,
          { type }
        );

        media.getTracks().forEach(track => track.stop());
        setRecording(false);

        if (!file.size) {
          setError("Recording is empty. Please try again.");
          return;
        }

        onCapture(file);
        setReady(true);
      };

      capture.start();
      setRecording(true);

      timer.current = setTimeout(() => {
        if (capture.state === "recording") {
          capture.stop();
        }
      }, 5000);

    } catch (err) {
      stream.current?.getTracks().forEach(t => t.stop());
      setRecording(false);
      setError(err.message || "Unable to access webcam.");
    }
  }

  return (
    <div className="webcam-capture">
      <strong>Direct webcam verification</strong>

      <video
        ref={preview}
        autoPlay
        muted
        playsInline
        style={{
          width: "100%",
          borderRadius: "12px",
          background: "#0f172a",
          display: recording ? "block" : "none"
        }}
      />

      <p>
        Look directly at the camera and blink twice
        during the five-second recording.
      </p>

      <button
        type="button"
        className="btn btn-primary"
        disabled={disabled || recording}
        onClick={start}
      >
        {recording
          ? "Recording... Blink twice"
          : "Record with webcam"}
      </button>

      {ready && (
        <p style={{ color: "#15803d" }}>
          Recording ready. Click Run verification below.
        </p>
      )}

      {error && <p role="alert">{error}</p>}
    </div>
  );
}


