import SavedVerificationHistory from "./SavedVerificationHistory";
import WebcamCapture from "./WebcamCapture";
import "./FaceVerificationPage.css";
import { useState, useEffect } from "react";
import {
  getScreeningHistory,
  verifySavedScreening,
  verifyIdentity
} from "../authApi";

export default function FaceVerificationPage() {
  const [records, setRecords] = useState([]);
  const [screeningId, setScreeningId] = useState("");
  const [mode, setMode] = useState("saved");
  const [document, setDocument] = useState(null);
  const [video, setVideo] = useState(null);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getScreeningHistory()
      .then(data => {
        const items = Array.isArray(data)
          ? data
          : data.items || data.screenings || data.history || [];

        setRecords(items);
      })
      .catch(err => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  async function submit(event) {
    event.preventDefault();
    setError("");
    setResult(null);

    if (!video) {
      setError("Please upload a blink challenge video.");
      return;
    }

    if (mode === "saved" && !screeningId) {
      setError("Please select an existing screening.");
      return;
    }

    if (mode === "new" && !document) {
      setError("Please upload an identity document.");
      return;
    }

    setBusy(true);

    try {
      const data = mode === "saved"
        ? await verifySavedScreening(screeningId, video)
        : await verifyIdentity(document, video);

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
    <div className="page face-verification-page">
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
              <span>Verification mode</span>
              <select
                value={mode}
                disabled={busy}
                onChange={e => {
                  setMode(e.target.value);
                  setResult(null);
                  setError("");
                }}
              >
                <option value="saved">
                  Verify existing document screening
                </option>
                <option value="new">
                  Upload a new document
                </option>
              </select>
            </label>

            {mode === "saved" ? (
              <label className="field">
                <span>Select document screening</span>
                <select
                  value={screeningId}
                  disabled={busy || loading}
                  onChange={e => {
                    setScreeningId(e.target.value);
                    setResult(null);
                  }}
                  required
                >
                  <option value="">
                    {loading
                      ? "Loading screenings..."
                      : "Select a screening"}
                  </option>

                  {records.map(record => {
                    const id = record.id
                      ?? record.screening_id
                      ?? record.screening?.id;

                    if (id == null) return null;

                    return (
                      <option key={id} value={id}>
                        #{id} - {
                          record.file_name
                          || record.document_name
                          || record.document?.file_name
                          || record.document_type
                          || "Identity document"
                        }
                      </option>
                    );
                  })}
                </select>

                {!loading && records.length === 0 && (
                  <p>
                    No screenings found. Complete a document
                    screening first.
                  </p>
                )}
              </label>
            ) : (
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
            )}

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
              />
            </label>

            <WebcamCapture
              disabled={busy}
              onCapture={file => {
                setVideo(file);
                setResult(null);
                setError("");
              }}
            />

            <p>
              Upload a short video showing one face
              blinking twice. Maximum size: 20 MB.
            </p>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={
                busy || !video ||
                (mode === "saved" && !screeningId) ||
                (mode === "new" && !document)
              }
            >
              {busy ? "Analyzing..." : "Run verification"}
            </button>

            {error && <p role="alert">{error}</p>}
          </form>
        </section>

        <section className="card">
          <h2>Verification results</h2>

          {!result && !busy && (
            <p>
              Select a document and upload a blink
              challenge video to begin.
            </p>
          )}

          {busy && (
            <p>Processing video and facial features...</p>
          )}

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

              <p>
                <strong>Database:</strong>{" "}
                {result.saved_to_database
                  ? "Results saved successfully"
                  : "Standalone analysis - not saved"}
              </p>

              {result.saved_to_database && (
                <>
                  <p>
                    <strong>Screening ID:</strong>{" "}
                    {result.screening_id}
                  </p>

                  <p>
                    <strong>Verification ID:</strong>{" "}
                    {result.verification_id}
                  </p>
                </>
              )}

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
    {mode === "saved" && screeningId && (
        <SavedVerificationHistory
          key={screeningId}
          screeningId={screeningId}
          refreshKey={result?.verification_id}
        />
      )}
      </div>
  );
}



