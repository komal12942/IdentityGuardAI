import { useEffect, useState } from "react";
import { getScreening } from "../authApi";

export default function SavedVerificationHistory({
  screeningId,
  refreshKey
}) {
  const [records, setRecords] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!screeningId) return;

    let active = true;

    getScreening(screeningId)
      .then(data => {
        if (active) {
          setRecords(data.face_verifications || []);
          setError("");
        }
      })
      .catch(err => {
        if (active) setError(err.message);
      });

    return () => {
      active = false;
    };
  }, [screeningId, refreshKey]);

  if (!screeningId) return null;

  return (
    <section className="card" style={{ marginTop: 24 }}>
      <h2>Saved verification history</h2>

      {error && <p role="alert">{error}</p>}

      {!records.length && !error && (
        <p>No saved verification records.</p>
      )}

      {[...records].reverse().map(item => (
        <div
          key={item.id}
          style={{
            padding: 16,
            marginBottom: 12,
            background: "#f8fafc",
            border: "1px solid #e2e8f0",
            borderRadius: 10
          }}
        >
          <strong>Verification #{item.id}</strong>

          <p>
            Similarity: {
              typeof item.similarity_score === "number"
                ? item.similarity_score.toFixed(4)
                : "Unavailable"
            }
          </p>

          <p>{item.remarks}</p>
        </div>
      ))}
    </section>
  );
}
