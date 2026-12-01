import { useState } from "react";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Cpu,
  ImageOff,
  Layers,
  RefreshCw,
  ScanLine,
  ShieldAlert
} from "lucide-react";

import { sampleFileUrl, getSampleFile, getSamples } from "../authApi";
import { useEffect } from "react";

import "./insights.css";

const CATEGORY_LABELS = {
  clean: "Clean · no deliberate edit",
  manipulated: "Synthetic local edit",
  challenging: "Challenging capture"
};

function categoryLabel(category) {
  return CATEGORY_LABELS[category] || "Synthetic sample";
}

/* ------------------------------------------------------------------ */
/* SAMPLE DOCUMENT GALLERY                                             */
/* ------------------------------------------------------------------ */

function SampleThumb({ sample }) {
  const [state, setState] = useState("loading");

  return (
    <div className={`sample-thumb ${state === "error" ? "is-error" : ""}`}>
      {state !== "error" && (
        <img
          src={sampleFileUrl(sample)}
          alt={sample.title}
          loading="lazy"
          onLoad={() => setState("ready")}
          onError={() => setState("error")}
        />
      )}

      {state === "loading" && <span className="sample-shimmer" aria-hidden="true" />}

      {state === "error" && (
        <div className="sample-thumb-fallback">
          <ImageOff size={20} />
          <span>Preview unavailable</span>
          <small>Open the backend URL directly to check the file.</small>
        </div>
      )}
    </div>
  );
}

export function SampleGallery({ onSelect, disabled }) {
  const [collection, setCollection] = useState(null);
  const [error, setError] = useState("");
  const [loadingId, setLoadingId] = useState("");

  useEffect(() => {
    let active = true;

    getSamples()
      .then(data => {
        if (active) setCollection(data);
      })
      .catch(err => {
        if (active) setError(err.message);
      });

    return () => {
      active = false;
    };
  }, []);

  async function applySample(sample) {
    if (disabled || loadingId) return;

    setLoadingId(sample.id);
    setError("");

    try {
      const file = await getSampleFile(sample);
      onSelect(file, sampleFileUrl(sample));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingId("");
    }
  }

  const samples = collection?.samples || [];

  return (
    <div className="sample-gallery">
      <div className="sample-gallery-head">
        <div>
          <strong>Synthetic collection</strong>
          <p>
            Generated cards for demonstration. They are not real identity
            documents, contain no personal data and carry no authenticity label.
          </p>
        </div>
        <span className="badge badge-neutral">{samples.length} files</span>
      </div>

      {error && (
        <div className="note note-warning">
          <AlertTriangle size={17} />
          <div>{error}</div>
        </div>
      )}

      {!collection && !error && (
        <p className="muted small">
          <RefreshCw size={13} className="spin" /> Loading samples…
        </p>
      )}

      {collection && samples.length === 0 && (
        <p className="muted small">
          No sample documents found. Run{" "}
          <code>python backend/scripts/make_sample_documents.py</code> to
          generate the collection.
        </p>
      )}

      {samples.length > 0 && (
        <div className="sample-grid">
          {samples.map(sample => (
            <article className="sample-card" key={sample.id}>
              <SampleThumb sample={sample} />

              <div className="sample-body">
                <div className="sample-title-row">
                  <h4>{sample.title}</h4>
                  <span className="sample-category">
                    {categoryLabel(sample.category)}
                  </span>
                </div>

                <p>{sample.description}</p>

                <button
                  type="button"
                  className="btn btn-secondary btn-sm btn-block"
                  disabled={disabled || loadingId === sample.id}
                  onClick={() => applySample(sample)}
                >
                  <Camera size={14} />
                  {loadingId === sample.id ? "Loading…" : "Use this sample"}
                </button>
              </div>
            </article>
          ))}
        </div>
      )}

      {collection?.disclaimer && (
        <p className="sample-disclaimer">{collection.disclaimer}</p>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* REVIEW PRIORITY                                                     */
/* ------------------------------------------------------------------ */

const LEVEL_TONE = {
  low: "success",
  medium: "warning",
  high: "danger",
  unavailable: "neutral"
};

export function ReviewPriorityCard({ assessment }) {
  if (!assessment) {
    return (
      <div className="note note-warning">
        <AlertTriangle size={17} />
        <div>No review priority is stored for this screening.</div>
      </div>
    );
  }

  const tone = LEVEL_TONE[assessment.level] || "neutral";
  const score = typeof assessment.score === "number" ? assessment.score : null;
  const width = score === null ? 0 : Math.max(3, Math.min(100, score));

  return (
    <div className="review-card">
      <div className="review-head">
        <div>
          <span className="mini-label">Rule-based triage</span>
          <h3>{assessment.label || "Review priority"}</h3>
        </div>

        <div className={`review-score review-${tone}`}>
          <strong>{score === null ? "—" : score}</strong>
          <span>of 100</span>
        </div>
      </div>

      <div className="review-track">
        <span className={`review-fill fill-${assessment.level || "unavailable"}`} style={{ width: `${width}%` }} />
      </div>

      {assessment.components?.length > 0 && (
        <div className="review-components">
          <div className="review-components-head">
            <span>Signal</span>
            <span>Status</span>
            <span>Points</span>
          </div>

          {assessment.components.map(component => (
            <div className="review-component" key={component.name}>
              <span>{String(component.name).replace(/_/g, " ")}</span>
              <span className="muted">
                {String(component.status).replace(/_/g, " ")}
              </span>
              <strong>+{component.contribution}</strong>
            </div>
          ))}
        </div>
      )}

      {assessment.findings?.length > 0 && (
        <ul className="review-findings">
          {assessment.findings.map((finding, index) => (
            <li key={index}>{finding}</li>
          ))}
        </ul>
      )}

      {assessment.recommendation && (
        <div className="note note-info">
          <CheckCircle2 size={17} />
          <div>{assessment.recommendation}</div>
        </div>
      )}

      <div className="note note-warning">
        <ShieldAlert size={17} />
        <div>{assessment.notice}</div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* FULL FINDINGS FOR ONE SCREENING                                     */
/* ------------------------------------------------------------------ */

function asNumber(value, digits = 2) {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

const INDICATOR_ROWS = [
  ["noise_level", "Noise level", 2],
  ["noise_heterogeneity", "Noise heterogeneity", 2],
  ["blockiness", "JPEG blockiness", 2],
  ["edge_density", "Edge density", 2],
  ["ela_max_block_score", "ELA max block score", 2],
  ["local_anomaly_count", "Local anomaly regions", 0]
];

function Section({ title, subtitle, icon: Icon, children }) {
  return (
    <section className="card">
      <header className="card-head">
        <div>
          <h2>{title}</h2>
          {subtitle && <p>{subtitle}</p>}
        </div>
        <span className="card-icon">
          <Icon size={18} />
        </span>
      </header>
      <div className="card-body">{children}</div>
    </section>
  );
}

export function ScreeningFindings({ result }) {
  if (!result) return null;

  const parsed = result.ocr?.extracted_fields;
  const fields = parsed?.fields ? Object.values(parsed.fields) : [];
  const missing = parsed?.missing || [];
  const tampering = result.tampering;
  const indicators = tampering?.details?.indicators || {};
  const attack = result.attack_indicator;
  const attackDetails = attack?.details || {};
  const attackIndicators = attackDetails.indicators || {};

  return (
    <div className="findings-stack">
      <Section
        title="Extracted fields"
        subtitle="Parsed from OCR text. A missing field is not evidence of forgery."
        icon={ScanLine}
      >
        {!result.ocr && (
          <div className="note note-warning">
            <AlertTriangle size={17} />
            <div>OCR produced no result for this screening.</div>
          </div>
        )}

        {result.ocr && fields.length === 0 && missing.length === 0 && (
          <div className="note note-warning">
            <AlertTriangle size={17} />
            <div>No fields were parsed from the extracted text.</div>
          </div>
        )}

        {fields.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Field</th>
                  <th>Value</th>
                  <th>Confidence</th>
                </tr>
              </thead>
              <tbody>
                {fields.map(field => (
                  <tr key={field.name}>
                    <td className="cell-strong">{field.label || field.name}</td>
                    <td>{field.value}</td>
                    <td>
                      {typeof field.confidence === "number"
                        ? field.confidence <= 1
                          ? `${(field.confidence * 100).toFixed(0)}%`
                          : `${field.confidence.toFixed(0)} / 100`
                        : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {missing.length > 0 && (
          <p className="muted small">Not found: {missing.join(", ")}</p>
        )}

        {result.ocr?.extracted_text && (
          <details className="disclosure">
            <summary>Raw OCR text</summary>
            <pre>{result.ocr.extracted_text}</pre>
          </details>
        )}
      </Section>

      <Section
        title="Tampering indicators"
        subtitle="Measured image signals. No value here proves alteration or authenticity."
        icon={Cpu}
      >
        {!tampering ? (
          <div className="note note-warning">
            <AlertTriangle size={17} />
            <div>The tampering module produced no result for this upload.</div>
          </div>
        ) : (
          <>
            <div className="kv-grid">
              {INDICATOR_ROWS.map(([key, label, digits]) => (
                <div className="kv" key={key}>
                  <span>{label}</span>
                  <strong>{asNumber(indicators[key], digits)}</strong>
                </div>
              ))}

              <div className="kv">
                <span>Assessment</span>
                <strong>{String(tampering.assessment).replace(/_/g, " ")}</strong>
              </div>
            </div>

            {tampering.details?.warnings?.length > 0 && (
              <ul className="bullet-list">
                {tampering.details.warnings.map((warning, index) => (
                  <li key={index}>{warning}</li>
                ))}
              </ul>
            )}

            {tampering.details?.limitations?.length > 0 && (
              <details className="disclosure">
                <summary>Module limitations</summary>
                <ul className="bullet-list disclosure-list">
                  {tampering.details.limitations.map((item, index) => (
                    <li key={index}>{item}</li>
                  ))}
                </ul>
              </details>
            )}
          </>
        )}
      </Section>

      <Section
        title="Experimental attack indicator"
        subtitle="MobileNetV2 (ONNX) score for one face-text manipulation family."
        icon={Layers}
      >
        {!attack ? (
          <div className="note note-warning">
            <AlertTriangle size={17} />
            <div>No attack-indicator row was stored for this screening.</div>
          </div>
        ) : (
          <>
            <div className="kv-grid">
              <div className="kv">
                <span>Score</span>
                <strong>{asNumber(attack.score, 4)}</strong>
              </div>
              <div className="kv">
                <span>Validation threshold</span>
                <strong>{asNumber(attack.threshold, 4)}</strong>
              </div>
              <div className="kv">
                <span>Status</span>
                <strong>{attack.status}</strong>
              </div>
              <div className="kv">
                <span>At or above threshold</span>
                <strong>
                  {attack.above_threshold === null ||
                  attack.above_threshold === undefined
                    ? "—"
                    : attack.above_threshold
                      ? "Yes (review prompt)"
                      : "No"}
                </strong>
              </div>
              <div className="kv">
                <span>Validation sensitivity</span>
                <strong>
                  {typeof attackIndicators.validated_sensitivity === "number"
                    ? `${(attackIndicators.validated_sensitivity * 100).toFixed(1)}%`
                    : "28.1%"}
                </strong>
              </div>
              <div className="kv">
                <span>Validation specificity</span>
                <strong>
                  {typeof attackIndicators.validated_specificity === "number"
                    ? `${(attackIndicators.validated_specificity * 100).toFixed(1)}%`
                    : "95.8%"}
                </strong>
              </div>
            </div>

            <div className="note note-warning">
              <ShieldAlert size={17} />
              <div>{attack.notice}</div>
            </div>
          </>
        )}
      </Section>

    </div>
  );
}
