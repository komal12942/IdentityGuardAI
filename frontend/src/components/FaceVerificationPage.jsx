import { useState } from "react";
import { verifyIdentity } from "../authApi";

export default function FaceVerificationPage() {
  const [document, setDocument] = useState(null);
  const [video, setVideo] = useState(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  async function submit(event) {
    event.preventDefault();

    if (!document || !video) {
      setError("Please select a document and a video.");
      return;
    }

    setBusy(true);
    setError("");
    setResult(null);

    try {
      const data = await verifyIdentity(document, video);
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const face = result?.face_verification;
  const liveness = result?.liveness;

  const limitations = [...new Set([
    ...(result?.limitations || []),
    ...(face?.limitations || []),
    ...(liveness?.limitations || [])
  ])];

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <span className="eyebrow">IDENTITY SCREENING</span>
          <h1>Face verification &amp; liveness</h1>
          <p>
            Compare a document photograph with a frame
            extracted from a blink challenge video.
          </p>
        </div>
      </header>

      <div className="grid grid-two">
        <section className="card">
          <h2>Identity verification</h2>

          <form onSubmit={submit}>
            <label className="field">
              <span>Identity document</span>
              <input
                type="file"
                accept="image/*"
                disabled={busy}
                onChange={e => {
                  setDocument(e.target.files[0] || null);
                  setResult(null);
                }}
                required
              />
            </label>

            <label className="field">
              <span>Blink challenge video</span>
              <input
                type="file"
                accept=".mp4,.webm,.avi,.mov"
                disabled={busy}
                onChange={e => {
                  setVideo(e.target.files[0] || null);
                  setResult(null);
                }}
                required
              />
            </label>

            <p>
              Record a short video with one face visible.
              Blink twice while facing the camera.
              Maximum video size: 20 MB.
            </p>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={busy || !document || !video}
            >
              {busy ? "Analyzing..." : "Run verification"}
            </button>

            {error && <p role="alert">{error}</p>}
          </form>
        </section>

        <section className="card">
          <h2>Verification results</h2>

          {!result && (
            <p>
              Upload a document and blink challenge video
              to view the analysis results.
            </p>
          )}

          {busy && <p>Processing video and facial features...</p>}

          {result && (
            <>
              <p>
                <strong>Analysis status:</strong>{" "}
                {result.status.replaceAll("_", " ")}
              </p>

              <p>
                <strong>Blinks detected:</strong>{" "}
                {liveness?.blink_count ?? 0}/
                {liveness?.required_blinks ?? 2}
              </p>

              <p>
                <strong>Blink challenge:</strong>{" "}
                {liveness?.challenge_completed
                  ? "Completed"
                  : "Not completed"}
              </p>

              <p>
                <strong>Document face:</strong>{" "}
                {face?.document_face?.status
                  ?.replaceAll("_", " ") || "Not analyzed"}
              </p>

              <p>
                <strong>Video face:</strong>{" "}
                {face?.selfie_face?.status
                  ?.replaceAll("_", " ") || "Not analyzed"}
              </p>

              <p>
                <strong>Cosine similarity:</strong>{" "}
                {typeof face?.similarity_score === "number"
                  ? face.similarity_score.toFixed(4)
                  : "Unavailable"}
              </p>

              <p>
                <strong>Decision:</strong> Manual review required
              </p>

              <p>{result.message}</p>

              {liveness?.error && <p>{liveness.error}</p>}
              {face?.error && <p>{face.error}</p>}
            </>
          )}
        </section>
      </div>

      <section className="card">
        <h2>Module limitations</h2>
        <ul className="bullet-list">
          {(limitations.length ? limitations : [
            "Blink detection is experimental.",
            "Prerecorded videos may bypass the challenge.",
            "Similarity is not an identity match probability.",
            "No validated acceptance threshold is available.",
            "Manual review is required."
          ]).map(item => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>
    </div>
  );
}
