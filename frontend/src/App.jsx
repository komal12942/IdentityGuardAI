import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Cpu,
  Database,
  Download,
  Eye,
  EyeOff,
  FileCheck2,
  FileSearch,
  FileText,
  Globe,
  History,
  Info,
  Layers,
  LayoutDashboard,
  Lock,
  LogOut,
  Mail,
  Menu,
  Plus,
  Printer,
  RefreshCw,
  ScanFace,
  ScanLine,
  Search,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  UploadCloud,
  User,
  X
} from "lucide-react";

import "./App.css";
import {
  SampleGallery,
  ScreeningFindings,
  ReviewPriorityCard
} from "./components/ScreeningInsights";
import {
  getToken,
  removeToken,
  registerUser,
  loginUser,
  getCurrentUser,
  updateProfile,
  logoutUser,
  createScreening,
  getScreeningHistory,
  getScreeningStats,
  getScreening,
  getScreeningDocument,
  deleteScreening
} from "./authApi";

/* ------------------------------------------------------------------ */
/* CONSTANTS                                                           */
/* ------------------------------------------------------------------ */

const NAV_SECTIONS = [
  {
    label: "Workspace",
    items: [
      { name: "Dashboard", icon: LayoutDashboard },
      { name: "Document Screening", icon: FileSearch },
      { name: "Screening Results", icon: FileCheck2 },
      { name: "OCR Extraction", icon: ScanLine },
      { name: "Screening History", icon: History },
      { name: "Reports", icon: BarChart3 }
    ]
  },
  {
    label: "Intelligence",
    items: [
      { name: "Fraud & Risk Intelligence", icon: ShieldAlert },
      { name: "Face Verification", icon: ScanFace }
    ]
  },
  {
    label: "Account",
    items: [
      { name: "My Profile", icon: User },
      { name: "Settings", icon: Settings }
    ]
  }
];

const DOCUMENT_TYPES = [
  "Identity Document",
  "Passport",
  "Driver's Licence",
  "National ID Card",
  "Residence Permit"
];

const REVIEW_LABELS = {
  low: "Low review priority",
  medium: "Medium review priority",
  high: "High review priority",
  unavailable: "Not available"
};

const ASSESSMENT_LABELS = {
  no_significant_anomalies: "No significant anomalies",
  potential_anomalies: "Potential anomalies",
  analysis_inconclusive: "Inconclusive"
};

const EMPTY_PROFILE = {
  name: "",
  email: "",
  phone: "",
  organization: "",
  joined: ""
};

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp", "image/bmp"];

/* ------------------------------------------------------------------ */
/* HELPERS                                                             */
/* ------------------------------------------------------------------ */

function reviewLabel(level) {
  return REVIEW_LABELS[level] || "Not available";
}

function reviewTone(level) {
  if (level === "high") return "danger";
  if (level === "medium") return "warning";
  if (level === "low") return "success";
  return "neutral";
}

function statusTone(status) {
  if (status === "Completed") return "success";
  if (status === "Failed") return "danger";
  return "warning";
}

function assessmentLabel(value) {
  return ASSESSMENT_LABELS[value] || "Not available";
}

function assessmentTone(value) {
  return value === "no_significant_anomalies" ? "success" : "warning";
}

function attackTone(attack) {
  if (attack?.status === "ok" && attack.above_threshold) return "warning";
  if (attack?.status === "ok") return "neutral";
  return "neutral";
}

function attackLabel(attack) {
  if (!attack) return "Not run";
  if (attack.status === "ok") {
    return attack.above_threshold ? "At/above threshold" : "Below threshold";
  }
  return "Unavailable";
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "—"
    : date.toLocaleDateString(undefined, {
        day: "2-digit",
        month: "short",
        year: "numeric"
      });
}

function formatDateTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "—"
    : date.toLocaleString(undefined, {
        day: "2-digit",
        month: "short",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit"
      });
}

function formatBytes(bytes) {
  if (typeof bytes !== "number" || bytes <= 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function initials(name) {
  const parts = String(name || "").trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "OP";
  return parts
    .slice(0, 2)
    .map(part => part[0].toUpperCase())
    .join("");
}

function formatUser(user) {
  return {
    name: user.full_name || "",
    email: user.email || "",
    phone: user.phone || "",
    organization: user.organization || "",
    joined: user.created_at ? new Date(user.created_at).toLocaleDateString() : ""
  };
}

function lastSevenDays(records) {
  const days = [];
  const counts = new Map();

  for (let offset = 6; offset >= 0; offset -= 1) {
    const date = new Date();
    date.setHours(0, 0, 0, 0);
    date.setDate(date.getDate() - offset);
    days.push(date);
    counts.set(date.toDateString(), 0);
  }

  records.forEach(record => {
    if (!record.created_at) return;
    const date = new Date(record.created_at);
    if (Number.isNaN(date.getTime())) return;
    const key = new Date(
      date.getFullYear(),
      date.getMonth(),
      date.getDate()
    ).toDateString();
    if (counts.has(key)) counts.set(key, counts.get(key) + 1);
  });

  return days.map(date => ({
    label: date.toLocaleDateString(undefined, { weekday: "short" }),
    full: date.toLocaleDateString(),
    count: counts.get(date.toDateString()) || 0
  }));
}

function downloadFile(name, content, type) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function toCsv(rows) {
  return rows
    .map(row =>
      row
        .map(cell => {
          const text = cell === null || cell === undefined ? "" : String(cell);
          return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
        })
        .join(",")
    )
    .join("\r\n");
}

/* ------------------------------------------------------------------ */
/* PRESENTATIONAL COMPONENTS                                           */
/* ------------------------------------------------------------------ */

function Badge({ tone = "neutral", children }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

function Card({ title, subtitle, icon: Icon, action, children, className = "" }) {
  return (
    <section className={`card ${className}`}>
      {(title || action) && (
        <header className="card-head">
          <div className="card-head-text">
            <h2>{title}</h2>
            {subtitle && <p>{subtitle}</p>}
          </div>

          {action ||
            (Icon && (
              <span className="card-icon">
                <Icon size={18} />
              </span>
            ))}
        </header>
      )}

      <div className="card-body">{children}</div>
    </section>
  );
}

function StatCard({ label, value, note, icon: Icon, tone = "blue" }) {
  return (
    <div className="stat-card">
      <div className="stat-head">
        <span className={`stat-icon stat-icon-${tone}`}>
          <Icon size={18} />
        </span>
        <span className="stat-label">{label}</span>
      </div>
      <div className="stat-value">{value}</div>
      {note && <p className="stat-note">{note}</p>}
    </div>
  );
}

function EmptyState({ icon: Icon = Info, title, description, action }) {
  return (
    <div className="empty-state">
      <span className="empty-icon">
        <Icon size={22} />
      </span>
      <h3>{title}</h3>
      {description && <p>{description}</p>}
      {action}
    </div>
  );
}

function Note({ tone = "info", icon: Icon = Info, children }) {
  return (
    <div className={`note note-${tone}`}>
      <Icon size={17} />
      <div>{children}</div>
    </div>
  );
}

function Skeleton({ rows = 3 }) {
  return (
    <div className="skeleton" aria-hidden="true">
      {Array.from({ length: rows }, (_, index) => (
        <div className="skeleton-row" key={index} />
      ))}
    </div>
  );
}

function Modal({ title, description, onClose, children }) {
  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-label={title}
        onClick={event => event.stopPropagation()}
      >
        <header className="modal-head">
          <div>
            <h2>{title}</h2>
            {description && <p>{description}</p>}
          </div>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close dialog"
            onClick={onClose}
          >
            <X size={18} />
          </button>
        </header>
        <div className="modal-body">{children}</div>
      </div>
    </div>
  );
}

function Spinner({ label }) {
  return (
    <span className="spinner-wrap">
      <RefreshCw size={15} className="spin" />
      {label}
    </span>
  );
}

/* Drop zone with drag-and-drop, live preview and validation messages. */

function UploadDropzone({ file, previewUrl, onSelect, onClear, disabled }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");

  function validate(selected) {
    if (!selected) return false;

    if (!ACCEPTED_TYPES.includes(selected.type)) {
      setError("Unsupported format. Upload a JPG, PNG, WEBP or BMP image.");
      return false;
    }

    if (selected.size > MAX_UPLOAD_BYTES) {
      setError("File is larger than the 10 MB limit.");
      return false;
    }

    setError("");
    return true;
  }

  return (
    <div className="dropzone-wrap">
      <div
        className={`dropzone ${dragging ? "is-dragging" : ""} ${
          file ? "has-file" : ""
        }`}
        onDragOver={event => {
          event.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={event => {
          event.preventDefault();
          setDragging(false);
          if (disabled) return;
          const selected = event.dataTransfer.files?.[0];
          if (validate(selected)) onSelect(selected);
        }}
      >
        <input
          ref={inputRef}
          type="file"
          hidden
          accept=".jpg,.jpeg,.png,.webp,.bmp"
          onChange={event => {
            const selected = event.target.files?.[0];
            if (validate(selected)) onSelect(selected);
            event.target.value = "";
          }}
        />

        {previewUrl ? (
          <div className="drop-preview">
            <img src={previewUrl} alt="Selected document preview" />
          </div>
        ) : (
          <span className="drop-icon">
            <UploadCloud size={22} />
          </span>
        )}

        <div className="drop-text">
          <strong>{file ? file.name : "Drop a document here"}</strong>
          <p>
            {file
              ? `${formatBytes(file.size)} · ready to screen`
              : "or choose a file from your computer"}
          </p>
        </div>

        <div className="drop-actions">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={disabled}
            onClick={() => inputRef.current?.click()}
          >
            {file ? "Replace file" : "Browse files"}
          </button>

          {file && (
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              disabled={disabled}
              onClick={() => {
                onClear();
                setError("");
              }}
            >
              <X size={14} /> Remove
            </button>
          )}
        </div>

        <p className="drop-meta">
          JPG, PNG, WEBP or BMP · maximum 10 MB · the uploaded image is kept
          with its screening record
        </p>
      </div>

      {error && (
        <p className="form-error" role="alert">
          <AlertTriangle size={14} /> {error}
        </p>
      )}
    </div>
  );
}

/* Review-priority gauge, 0-100. Never labelled as a fraud probability. */

function ReviewGauge({ score }) {
  const value = typeof score === "number" ? Math.max(0, Math.min(100, score)) : null;
  const level = value === null ? "unavailable" : value >= 60 ? "high" : value >= 25 ? "medium" : "low";
  const circumference = Math.PI * 84;
  const filled = value === null ? 0 : (value / 100) * circumference;

  return (
    <div className="gauge">
      <svg viewBox="0 0 200 118" role="img" aria-label="Review priority score">
        <path
          d="M16 104a84 84 0 0 1 168 0"
          fill="none"
          stroke="#E7EDF6"
          strokeWidth="14"
          strokeLinecap="round"
        />
        <path
          d="M16 104a84 84 0 0 1 168 0"
          fill="none"
          stroke={`var(--gauge-${level})`}
          strokeWidth="14"
          strokeLinecap="round"
          strokeDasharray={`${filled} ${circumference}`}
          className="gauge-fill"
        />
        <text x="100" y="86" textAnchor="middle" className="gauge-value">
          {value === null ? "—" : value}
        </text>
        <text x="100" y="106" textAnchor="middle" className="gauge-caption">
          REVIEW PRIORITY / 100
        </text>
      </svg>

      <div className="gauge-legend">
        <span>
          <i className="dot dot-low" /> Low
        </span>
        <span>
          <i className="dot dot-medium" /> Medium
        </span>
        <span>
          <i className="dot dot-high" /> High
        </span>
      </div>
    </div>
  );
}

/* Seven-day screening volume from the user's own records. */

function TrendChart({ records }) {
  const days = useMemo(() => lastSevenDays(records), [records]);
  const max = Math.max(1, ...days.map(day => day.count));
  const total = days.reduce((sum, day) => sum + day.count, 0);

  return (
    <div className="trend">
      <div className="trend-head">
        <div>
          <span className="trend-total">{total}</span>
          <span className="trend-total-label">
            {total === 1 ? "screening" : "screenings"} in the last 7 days
          </span>
        </div>
      </div>

      <div className="trend-bars">
        {days.map(day => (
          <div className="trend-col" key={day.full}>
            <span className="trend-count">{day.count || ""}</span>
            <div className="trend-track">
              <div
                className={`trend-bar ${day.count === 0 ? "is-empty" : ""}`}
                style={{ height: day.count === 0 ? 0 : `${Math.max(6, (day.count / max) * 100)}%` }}
                title={`${day.count} screening(s) on ${day.full}`}
              />
            </div>
            <span className="trend-label">{day.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

/* Review-priority distribution from the stats endpoint. */

function ReviewDistribution({ stats }) {
  const levels = [
    { key: "low", label: "Low", tone: "low" },
    { key: "medium", label: "Medium", tone: "medium" },
    { key: "high", label: "High", tone: "high" },
    { key: "unavailable", label: "Not available", tone: "unavailable" }
  ];
  const counts = stats?.review_by_level || {};
  const total = levels.reduce((sum, item) => sum + (counts[item.key] || 0), 0);

  return (
    <div className="distribution">
      <div className="distribution-bar" aria-hidden="true">
        {levels.map(item =>
          counts[item.key] ? (
            <span
              key={item.key}
              className={`distribution-seg seg-${item.tone}`}
              style={{ flexGrow: counts[item.key] }}
            />
          ) : null
        )}
        {total === 0 && <span className="distribution-seg seg-empty" />}
      </div>

      <ul className="distribution-list">
        {levels.map(item => (
          <li key={item.key}>
            <span>
              <i className={`dot dot-${item.tone}`} />
              {item.label}
            </span>
            <strong>{counts[item.key] || 0}</strong>
          </li>
        ))}
      </ul>

      {total === 0 && (
        <p className="muted small">
          No review priorities stored yet. Run a screening to populate the
          triage queue.
        </p>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* AUTHENTICATION                                                      */
/* ------------------------------------------------------------------ */

function AuthScreen({ onLogin, message }) {
  const [mode, setMode] = useState("login");
  const [showPassword, setShowPassword] = useState(false);
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [error, setError] = useState(message || "");
  const [success, setSuccess] = useState("");
  const [loading, setLoading] = useState(false);

  const isRegister = mode === "register";

  function switchMode(next) {
    setMode(next);
    setError("");
    setSuccess("");
    setPassword("");
    setConfirmPassword("");
    setShowPassword(false);
  }

  async function handleSubmit(event) {
    event.preventDefault();

    if (loading) return;
    setError("");
    setSuccess("");

    if (isRegister) {
      if (!fullName.trim()) {
        setError("Please enter your full name.");
        return;
      }
      if (password.length < 8) {
        setError("Password must contain at least 8 characters.");
        return;
      }
      if (password !== confirmPassword) {
        setError("Passwords do not match.");
        return;
      }
    }

    setLoading(true);

    try {
      if (isRegister) {
        await registerUser(fullName.trim(), email.trim(), password);
        setSuccess("Account created. Sign in to open your workspace.");
        setMode("login");
        setPassword("");
        setConfirmPassword("");
      } else {
        const user = await loginUser(email.trim(), password);
        onLogin(user);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="auth-layout">
      <aside className="auth-aside">
        <div className="auth-brand">
          <span className="brand-mark">
            <ShieldCheck size={22} />
          </span>
          <span>
            IdentityGuard <em>AI</em>
          </span>
        </div>

        <div className="auth-copy">
          <span className="eyebrow">DOCUMENT SCREENING WORKSPACE</span>
          <h1>
            Structured document review,
            <br />
            built for human decisions.
          </h1>
          <p>
            OCR field extraction, tampering indicators, an experimental
            attack indicator and an explainable review-priority triage in one
            auditable workflow.
          </p>

          <ul className="auth-features">
            <li>
              <ScanLine size={17} />
              Extracted fields with per-field confidence
            </li>
            <li>
              <Cpu size={17} />
              Tampering evidence, never a verdict
            </li>
            <li>
              <ShieldAlert size={17} />
              Rule-based triage that explains itself
            </li>
          </ul>
        </div>

        <p className="auth-footnote">
          Experimental system. Outputs support a human reviewer and are not an
          authenticity decision.
        </p>
      </aside>

      <main className="auth-main">
        <form className="auth-card" onSubmit={handleSubmit}>
          <div className="auth-tabs" role="tablist" aria-label="Authentication mode">
            <button
              type="button"
              role="tab"
              aria-selected={!isRegister}
              className={!isRegister ? "active" : ""}
              onClick={() => switchMode("login")}
            >
              Sign in
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={isRegister}
              className={isRegister ? "active" : ""}
              onClick={() => switchMode("register")}
            >
              Create account
            </button>
          </div>

          <h2>{isRegister ? "Create your workspace" : "Sign in to continue"}</h2>
          <p className="auth-subtitle">
            {isRegister
              ? "Register an operator account for this local installation."
              : "Use your operator credentials to open the screening workspace."}
          </p>

          {error && (
            <div className="auth-alert" role="alert">
              <AlertTriangle size={16} />
              <span>{error}</span>
            </div>
          )}

          {success && (
            <div className="auth-alert auth-alert-success" role="status">
              <CheckCircle2 size={16} />
              <span>{success}</span>
            </div>
          )}

          {isRegister && (
            <label className="field">
              <span>Full name</span>
              <div className="input">
                <User size={16} />
                <input
                  value={fullName}
                  onChange={event => setFullName(event.target.value)}
                  placeholder="Alex Morgan"
                  maxLength={100}
                  autoComplete="name"
                  required
                />
              </div>
            </label>
          )}

          <label className="field">
            <span>Email address</span>
            <div className="input">
              <Mail size={16} />
              <input
                type="email"
                value={email}
                onChange={event => setEmail(event.target.value)}
                placeholder="operator@example.com"
                autoComplete="email"
                required
              />
            </div>
          </label>

          <label className="field">
            <span>Password</span>
            <div className="input">
              <Lock size={16} />
              <input
                type={showPassword ? "text" : "password"}
                value={password}
                onChange={event => setPassword(event.target.value)}
                placeholder={isRegister ? "At least 8 characters" : "Your password"}
                minLength={isRegister ? 8 : 1}
                maxLength={128}
                autoComplete={isRegister ? "new-password" : "current-password"}
                required
              />
              <button
                type="button"
                className="icon-btn input-action"
                aria-label="Toggle password visibility"
                onClick={() => setShowPassword(!showPassword)}
              >
                {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
              </button>
            </div>
          </label>

          {isRegister && (
            <label className="field">
              <span>Confirm password</span>
              <div className="input">
                <Lock size={16} />
                <input
                  type={showPassword ? "text" : "password"}
                  value={confirmPassword}
                  onChange={event => setConfirmPassword(event.target.value)}
                  placeholder="Re-enter your password"
                  maxLength={128}
                  autoComplete="new-password"
                  required
                />
              </div>
            </label>
          )}

          <button className="btn btn-primary btn-block" type="submit" disabled={loading}>
            {loading ? (
              <Spinner label="Please wait" />
            ) : (
              <>
                {isRegister ? "Create account" : "Sign in"}
                <ArrowRight size={16} />
              </>
            )}
          </button>

          <p className="auth-note">
            <Lock size={13} /> JWT session · credentials stay in your local
            SQLite database
          </p>
        </form>
      </main>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* MAIN APPLICATION                                                    */
/* ------------------------------------------------------------------ */

function App() {
  const [authLoading, setAuthLoading] = useState(true);
  const [loggedIn, setLoggedIn] = useState(false);
  const [authMessage, setAuthMessage] = useState("");

  const [page, setPage] = useState("Dashboard");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [logoutOpen, setLogoutOpen] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deleting, setDeleting] = useState(false);

  const [profile, setProfile] = useState({ ...EMPTY_PROFILE });
  const [profileDraft, setProfileDraft] = useState({ ...EMPTY_PROFILE });
  const [profileSaving, setProfileSaving] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);

  const [records, setRecords] = useState([]);
  const [stats, setStats] = useState(null);
  const [dataLoading, setDataLoading] = useState(false);
  const [dataError, setDataError] = useState("");
  const [refreshing, setRefreshing] = useState(false);

  const [documentFile, setDocumentFile] = useState(null);
  const [documentType, setDocumentType] = useState(DOCUMENT_TYPES[0]);
  const [previewUrl, setPreviewUrl] = useState("");
  const [scanning, setScanning] = useState(false);
  const [result, setResult] = useState(null);
  const [notice, setNotice] = useState(null);

  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [reviewFilter, setReviewFilter] = useState("all");

  const [reportMode, setReportMode] = useState("screening");
  const [reportId, setReportId] = useState("");
  const [reportDetail, setReportDetail] = useState(null);
  const [reportLoading, setReportLoading] = useState(false);

  const [backendStatus, setBackendStatus] = useState("Checking");
  const [animations, setAnimations] = useState(true);

  const profileMenuRef = useRef(null);
  const previewRef = useRef("");
  const previewTokenRef = useRef(0);

  const notify = useCallback((text, tone = "info") => {
    setNotice({ text, tone });
  }, []);

  /* Local preview lifecycle ------------------------------------------ */

  const releasePreview = useCallback(() => {
    // A pending record fetch must not install an image after the preview was
    // cleared or replaced.
    previewTokenRef.current += 1;

    if (previewRef.current) {
      URL.revokeObjectURL(previewRef.current);
      previewRef.current = "";
    }
  }, []);

  const showLocalPreview = useCallback(
    file => {
      releasePreview();
      if (file) {
        previewRef.current = URL.createObjectURL(file);
        setPreviewUrl(previewRef.current);
      } else {
        setPreviewUrl("");
      }
    },
    [releasePreview]
  );

  /**
   * Show the image the backend stored for one record.
   *
   * The file is fetched from the record's own preview endpoint with the bearer
   * token, so a screening can never display the previously selected file or
   * another record's document.
   */
  const showRecordPreview = useCallback(
    async detail => {
      releasePreview();
      setPreviewUrl("");

      if (!detail?.id || !detail?.preview_url) return;

      const token = previewTokenRef.current;

      try {
        const blob = await getScreeningDocument(detail.id);

        if (previewTokenRef.current !== token) return;

        const url = URL.createObjectURL(blob);
        previewRef.current = url;
        setPreviewUrl(url);
      } catch {
        if (previewTokenRef.current !== token) return;
        setPreviewUrl("");
      }
    },
    [releasePreview]
  );

  useEffect(() => () => releasePreview(), [releasePreview]);

  /* Session restore --------------------------------------------------- */

  useEffect(() => {
    let active = true;

    async function restore() {
      if (!getToken()) {
        if (active) setAuthLoading(false);
        return;
      }

      try {
        const user = await getCurrentUser();
        if (active) applyUser(user);
      } catch (err) {
        if (active) {
          removeToken();
          setAuthMessage(
            err.status === 401
              ? "Your session has expired. Please sign in again."
              : err.message
          );
        }
      } finally {
        if (active) setAuthLoading(false);
      }
    }

    restore();
    return () => {
      active = false;
    };
  }, []);

  function applyUser(user) {
    const account = formatUser(user);
    setProfile(account);
    setProfileDraft({ ...account });
    setLoggedIn(true);
    setAuthMessage("");
    setPage("Dashboard");
    loadData();
    checkBackend();
  }

  const loadData = useCallback(async () => {
    setDataLoading(true);
    setDataError("");

    try {
      const [history, summary] = await Promise.all([
        getScreeningHistory(),
        getScreeningStats()
      ]);

      if (!getToken()) return;
      setRecords(Array.isArray(history) ? history : []);
      setStats(summary);
    } catch (err) {
      if (err.status === 401) {
        clearWorkspace();
        setAuthMessage("Session expired. Please sign in again.");
      } else {
        setDataError(err.message);
      }
    } finally {
      setDataLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!loggedIn) return;

    let active = true;

    async function validate() {
      try {
        await getCurrentUser();
      } catch (err) {
        if (active && err.status === 401) {
          clearWorkspace();
          setAuthMessage("Session expired. Please sign in again.");
        }
      }
    }

    const timer = setInterval(validate, 60000);
    return () => {
      active = false;
      clearInterval(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loggedIn]);

  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(null), 6000);
    return () => clearTimeout(timer);
  }, [notice]);

  useEffect(() => {
    function onPointerDown(event) {
      if (profileMenuRef.current && !profileMenuRef.current.contains(event.target)) {
        setProfileOpen(false);
      }
    }

    function onKeyDown(event) {
      if (event.key === "Escape") {
        setProfileOpen(false);
        setLogoutOpen(false);
        setDeleteTarget(null);
        setSidebarOpen(false);
      }
    }

    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, []);

  /* Auth actions ------------------------------------------------------ */

  function clearWorkspace() {
    removeToken();
    setLoggedIn(false);
    setLogoutOpen(false);
    setProfileOpen(false);
    setSidebarOpen(false);
    setDocumentFile(null);
    setDocumentType(DOCUMENT_TYPES[0]);
    releasePreview();
    setPreviewUrl("");
    setResult(null);
    setRecords([]);
    setStats(null);
    setReportDetail(null);
    setReportId("");
    setScanning(false);
    setNotice(null);
    setProfile({ ...EMPTY_PROFILE });
    setProfileDraft({ ...EMPTY_PROFILE });
    setSearch("");
    setStatusFilter("all");
    setReviewFilter("all");
    setPage("Dashboard");
  }

  async function handleLogout() {
    if (loggingOut) return;
    setLoggingOut(true);
    let message = "";

    try {
      await logoutUser();
    } catch (err) {
      if (err.status !== 401) {
        message = "Signed out locally; server logout could not be confirmed.";
      }
    } finally {
      clearWorkspace();
      setAuthMessage(message);
      setLoggingOut(false);
    }
  }

  async function saveProfile(event) {
    event.preventDefault();
    if (profileSaving) return;

    if (!profileDraft.name.trim()) {
      notify("Please enter your full name.", "warning");
      return;
    }

    setProfileSaving(true);

    try {
      const response = await updateProfile({
        ...profileDraft,
        name: profileDraft.name.trim()
      });
      const updated = formatUser(response.user);
      setProfile(updated);
      setProfileDraft({ ...updated });
      notify("Profile updated.", "success");
    } catch (err) {
      if (err.status === 401) {
        clearWorkspace();
        setAuthMessage("Session expired. Please sign in again.");
      } else {
        notify(err.message, "danger");
      }
    } finally {
      setProfileSaving(false);
    }
  }

  /* Navigation -------------------------------------------------------- */

  function navigate(nextPage) {
    setPage(nextPage);
    setSidebarOpen(false);
    setProfileOpen(false);
    window.scrollTo({ top: 0 });
  }

  /* Data actions ------------------------------------------------------ */

  async function refreshData({ silent = false } = {}) {
    if (!silent) setRefreshing(true);
    try {
      const [history, summary] = await Promise.all([
        getScreeningHistory(),
        getScreeningStats()
      ]);
      if (!getToken()) return;
      setRecords(Array.isArray(history) ? history : []);
      setStats(summary);
      setDataError("");
    } catch (err) {
      if (err.status === 401) {
        clearWorkspace();
        setAuthMessage("Session expired. Please sign in again.");
      } else {
        notify(err.message, "danger");
      }
    } finally {
      setRefreshing(false);
    }
  }

  async function checkBackend() {
    setBackendStatus("Checking");
    try {
      const response = await fetch("/api/v1/health");
      const data = await response.json().catch(() => ({}));
      setBackendStatus(response.ok && data.status === "healthy" ? "Online" : "Degraded");
    } catch {
      setBackendStatus("Offline");
    }
  }

  async function runScreening() {
    if (scanning || !documentFile) return;

    setScanning(true);
    setResult(null);

    try {
      const detail = await createScreening(documentFile, documentType);
      if (!getToken()) return;

      setResult(detail);
      setReportId(String(detail.id));
      setReportDetail(detail);
      showRecordPreview(detail);

      notify(
        detail.status === "Completed"
          ? "Screening completed and saved."
          : "Screening finished with module errors. See the report.",
        detail.status === "Completed" ? "success" : "warning"
      );

      navigate("Screening Results");
    } catch (err) {
      if (err.status === 401) {
        clearWorkspace();
        setAuthMessage("Session expired. Please sign in again.");
      } else {
        notify(err.message, "danger");
      }
    } finally {
      setScanning(false);
      await refreshData({ silent: true });
    }
  }

  async function loadReport(id) {
    setReportId(id || "");

    if (!id) {
      setReportDetail(null);
      return;
    }

    setReportLoading(true);

    try {
      const detail = await getScreening(id);
      if (!getToken()) return;
      setReportDetail(detail);
    } catch (err) {
      notify(err.message, "danger");
    } finally {
      setReportLoading(false);
    }
  }

  async function openRecord(record) {
    try {
      const detail = await getScreening(record.id);
      if (!getToken()) return;
      setResult(detail);
      setReportId(String(detail.id));
      setReportDetail(detail);
      showRecordPreview(detail);
      setPage("Screening Results");
      window.scrollTo({ top: 0 });
    } catch (err) {
      if (err.status === 401) {
        clearWorkspace();
        setAuthMessage("Session expired. Please sign in again.");
      } else {
        notify(err.message, "danger");
      }
    }
  }

  async function confirmDelete() {
    if (!deleteTarget || deleting) return;

    setDeleting(true);

    try {
      await deleteScreening(deleteTarget.id);
      if (result?.id === deleteTarget.id) {
        setResult(null);
        setPreviewUrl("");
        releasePreview();
      }
      if (reportId === String(deleteTarget.id)) {
        setReportId("");
        setReportDetail(null);
      }
      notify("Screening deleted.", "success");
      setDeleteTarget(null);
      await refreshData({ silent: true });
    } catch (err) {
      notify(err.message, "danger");
    } finally {
      setDeleting(false);
    }
  }

  function selectFile(file) {
    setDocumentFile(file);
    setDocumentType(current => current || DOCUMENT_TYPES[0]);
    showLocalPreview(file);
    setResult(null);
  }

  function clearFile() {
    setDocumentFile(null);
    releasePreview();
    setPreviewUrl("");
  }

  function selectSample(file, url) {
    setDocumentFile(file);
    releasePreview();
    setPreviewUrl(url);
    setResult(null);
    notify(`Sample loaded: ${file.name}. Start screening to analyse it.`, "info");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  /* Derived values ---------------------------------------------------- */

  const filteredRecords = useMemo(() => {
    const query = search.trim().toLowerCase();

    return records.filter(record => {
      const matchesQuery =
        !query ||
        `${record.file_name || ""} ${record.document_type || ""} ${record.status}`
          .toLowerCase()
          .includes(query);
      const matchesStatus =
        statusFilter === "all" || record.status === statusFilter;
      const matchesReview =
        reviewFilter === "all" || (record.review_level || "unavailable") === reviewFilter;

      return matchesQuery && matchesStatus && matchesReview;
    });
  }, [records, search, statusFilter, reviewFilter]);

  const awaitingReview =
    (stats?.high_review || 0) + (stats?.medium_review || 0);

  /* Page: Dashboard --------------------------------------------------- */

  function renderDashboard() {
    const recent = records.slice(0, 5);

    return (
      <div className="page">
        <header className="page-head">
          <div>
            <span className="eyebrow">WORKSPACE OVERVIEW</span>
            <h1>Welcome back, {profile.name.split(" ")[0] || "operator"}</h1>
            <p>
              Screen a document, review the module evidence and prioritise the
              documents that need a human decision.
            </p>
          </div>

          <div className="page-actions">
            <button className="btn btn-secondary" onClick={() => navigate("Screening History")}>
              <History size={16} /> History
            </button>
            <button className="btn btn-primary" onClick={() => navigate("Document Screening")}>
              <Plus size={16} /> New screening
            </button>
          </div>
        </header>

        {dataError && (
          <Note tone="danger" icon={AlertTriangle}>
            {dataError}{" "}
            <button className="link-btn" onClick={() => refreshData()}>
              Retry
            </button>
          </Note>
        )}

        <div className="stat-grid">
          <StatCard
            label="Total screenings"
            value={dataLoading ? "—" : stats?.total ?? 0}
            note={`${stats?.completed ?? 0} completed · ${stats?.failed ?? 0} with module errors`}
            icon={Layers}
            tone="blue"
          />
          <StatCard
            label="Completed screenings"
            value={dataLoading ? "—" : stats?.completed ?? 0}
            note="All required modules returned a result"
            icon={CheckCircle2}
            tone="green"
          />
          <StatCard
            label="Awaiting human review"
            value={dataLoading ? "—" : awaitingReview}
            note={`${stats?.high_review ?? 0} high · ${stats?.medium_review ?? 0} medium priority`}
            icon={Clock}
            tone="amber"
          />
          <StatCard
            label="Potential anomalies"
            value={dataLoading ? "—" : stats?.potential_anomalies ?? 0}
            note="Tampering indicators suggested review"
            icon={AlertTriangle}
            tone="red"
          />
        </div>

        <div className="grid grid-main">
          <Card
            title="Recent screening activity"
            subtitle="Latest records saved for your account"
            icon={Activity}
            action={
              <button className="link-btn" onClick={() => navigate("Screening History")}>
                View all <ChevronRight size={14} />
              </button>
            }
          >
            {dataLoading ? (
              <Skeleton rows={4} />
            ) : recent.length === 0 ? (
              <EmptyState
                icon={FileSearch}
                title="No screenings yet"
                description="Upload an identity document or load a synthetic sample to run the first screening."
                action={
                  <button
                    className="btn btn-primary btn-sm"
                    onClick={() => navigate("Document Screening")}
                  >
                    Start a screening
                  </button>
                }
              />
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Document</th>
                      <th>Date</th>
                      <th>Review priority</th>
                      <th>Status</th>
                      <th aria-label="Open" />
                    </tr>
                  </thead>
                  <tbody>
                    {recent.map(record => (
                      <tr key={record.id}>
                        <td className="cell-strong">{record.file_name || "Document"}</td>
                        <td className="nowrap">{formatDate(record.created_at)}</td>
                        <td>
                          {record.review_level ? (
                            <Badge tone={reviewTone(record.review_level)}>
                              {reviewLabel(record.review_level)}
                              {typeof record.review_score === "number"
                                ? ` · ${record.review_score}`
                                : ""}
                            </Badge>
                          ) : (
                            <span className="muted">—</span>
                          )}
                        </td>
                        <td>
                          <Badge tone={statusTone(record.status)}>{record.status}</Badge>
                        </td>
                        <td className="cell-action">
                          <button
                            className="icon-btn"
                            aria-label={`Open ${record.file_name || "screening"}`}
                            onClick={() => openRecord(record)}
                          >
                            <ArrowUpRight size={16} />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>

          <Card
            title="Review priority queue"
            subtitle="Rule-based triage of saved screenings"
            icon={ShieldAlert}
            action={
              <button
                className="link-btn"
                onClick={() => navigate("Fraud & Risk Intelligence")}
              >
                Details <ChevronRight size={14} />
              </button>
            }
          >
            <ReviewDistribution stats={stats} />
          </Card>
        </div>

        <div className="grid grid-two">
          <Card title="Screening volume" subtitle="Last seven days" icon={BarChart3}>
            <TrendChart records={records} />
          </Card>

          <Card title="Quick actions" subtitle="Common next steps" icon={ArrowRight}>
            <ul className="action-list">
              <li>
                <button className="action-row" onClick={() => navigate("Document Screening")}>
                  <span className="action-icon">
                    <UploadCloud size={18} />
                  </span>
                  <span>
                    <strong>Screen a document</strong>
                    <small>Upload an image or use a synthetic sample</small>
                  </span>
                  <ChevronRight size={16} />
                </button>
              </li>
              <li>
                <button className="action-row" onClick={() => navigate("Screening History")}>
                  <span className="action-icon">
                    <History size={18} />
                  </span>
                  <span>
                    <strong>Review saved results</strong>
                    <small>Search, filter and open stored screenings</small>
                  </span>
                  <ChevronRight size={16} />
                </button>
              </li>
              <li>
                <button className="action-row" onClick={() => navigate("Reports")}>
                  <span className="action-icon">
                    <FileText size={18} />
                  </span>
                  <span>
                    <strong>Generate a report</strong>
                    <small>Printable screening report from stored data</small>
                  </span>
                  <ChevronRight size={16} />
                </button>
              </li>
            </ul>
          </Card>
        </div>

        <Note tone="info" icon={ShieldCheck}>
          <strong>Human review support.</strong> Tampering indicators and the
          experimental attack indicator are signals for a reviewer, not proof
          of forgery. Issuer-database verification, face matching and liveness
          detection are not implemented.
        </Note>
      </div>
    );
  }

  /* Page: Document Screening ------------------------------------------ */

  function renderScreening() {
    const modules = [
      {
        name: "Image preprocessing",
        detail: "Orientation, resize and denoise",
        status: result ? "Completed" : documentFile ? "Ready" : "Idle",
        icon: Layers,
        tone: result ? "success" : "neutral"
      },
      {
        name: "OCR field extraction",
        detail: result?.ocr ? "Text and fields saved" : "Runs during screening",
        status: result?.ocr ? "Completed" : "Idle",
        icon: ScanLine,
        tone: result?.ocr ? "success" : "neutral"
      },
      {
        name: "Tampering indicators",
        detail: result?.tampering
          ? assessmentLabel(result.tampering.assessment)
          : "Error level, noise, compression, ELA",
        status: result?.tampering ? "Completed" : "Idle",
        icon: ShieldAlert,
        tone: result?.tampering ? assessmentTone(result.tampering.assessment) : "neutral"
      },
      {
        name: "Attack indicator (experimental)",
        detail: result?.attack_indicator
          ? `Score ${typeof result.attack_indicator.score === "number" ? result.attack_indicator.score.toFixed(3) : "—"}`
          : "MobileNetV2 ONNX model",
        status: result ? attackLabel(result.attack_indicator) : "Idle",
        icon: Cpu,
        tone: result ? attackTone(result.attack_indicator) : "neutral"
      },
      {
        name: "Review-priority triage",
        detail: result?.risk_assessment
          ? `${reviewLabel(result.risk_assessment.level)} · ${result.risk_assessment.score ?? "—"}/100`
          : "Explainable fixed-weight rules",
        status: result?.risk_assessment ? "Completed" : "Idle",
        icon: FileCheck2,
        tone: result?.risk_assessment ? "success" : "neutral"
      }
    ];

    return (
      <div className="page">
        <header className="page-head">
          <div>
            <span className="eyebrow">DOCUMENT SCREENING</span>
            <h1>Screen an identity document</h1>
            <p>
              Upload an image to run preprocessing, OCR, tampering analysis, the
              experimental attack indicator and the review-priority triage.
            </p>
          </div>
        </header>

        <div className="grid grid-screen">
          <Card title="1. Select a document" subtitle="JPG, PNG, WEBP or BMP · up to 10 MB" icon={UploadCloud}>
            <UploadDropzone
              file={documentFile}
              previewUrl={previewUrl}
              onSelect={selectFile}
              onClear={clearFile}
              disabled={scanning}
            />

            <div className="form-row">
              <label className="field">
                <span>Document type</span>
                <div className="input">
                  <FileText size={16} />
                  <select
                    value={documentType}
                    onChange={event => setDocumentType(event.target.value)}
                    disabled={scanning}
                  >
                    {DOCUMENT_TYPES.map(type => (
                      <option key={type} value={type}>
                        {type}
                      </option>
                    ))}
                  </select>
                </div>
              </label>
            </div>

            <button
              className="btn btn-primary btn-block"
              disabled={!documentFile || scanning}
              onClick={runScreening}
            >
              {scanning ? (
                <Spinner label="Screening document…" />
              ) : (
                <>
                  <ScanLine size={17} /> Start screening
                </>
              )}
            </button>

            {!documentFile && (
              <p className="muted small">
                Select a file or load one of the synthetic samples below. No
                document is screened until you start the workflow.
              </p>
            )}
          </Card>

          <Card title="2. What runs on the backend" subtitle="Module status for this session" icon={Cpu}>
            <ul className="module-list">
              {modules.map(module => {
                const Icon = module.icon;
                return (
                  <li className="module-row" key={module.name}>
                    <span className="module-icon">
                      <Icon size={17} />
                    </span>
                    <span className="module-text">
                      <strong>{module.name}</strong>
                      <small>{module.detail}</small>
                    </span>
                    <Badge tone={module.tone}>{module.status}</Badge>
                  </li>
                );
              })}
            </ul>

            {result && (
              <div className="result-strip">
                <div>
                  <strong>{result.file_name}</strong>
                  <small>
                    {result.status} · {formatDateTime(result.created_at)}
                  </small>
                </div>
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() => navigate("Screening Results")}
                >
                  Open report <ArrowUpRight size={14} />
                </button>
              </div>
            )}

            <Note tone="info" icon={Info}>
              A completed screening saves the module outputs, the review
              priority and the uploaded image, so the record always previews
              its own document.
            </Note>
          </Card>
        </div>

        <Card
          title="Synthetic sample documents"
          subtitle="Generated cards for testing — not real identity documents"
          icon={FileSearch}
        >
          <SampleGallery onSelect={selectSample} disabled={scanning} />
        </Card>
      </div>
    );
  }

  /* Page: Screening Results ------------------------------------------- */

  function renderResults() {
    if (!result) {
      return (
        <div className="page">
          <header className="page-head">
            <div>
              <span className="eyebrow">SCREENING RESULTS</span>
              <h1>Saved screening report</h1>
              <p>Open a record from history or run a new screening.</p>
            </div>
          </header>

          <Card>
            <EmptyState
              icon={FileCheck2}
              title="No screening selected"
              description="Screen a document or open a record from Screening History to see its OCR fields, tampering evidence, model score and review priority."
              action={
                <div className="button-row">
                  <button className="btn btn-primary btn-sm" onClick={() => navigate("Document Screening")}>
                    Screen a document
                  </button>
                  <button className="btn btn-secondary btn-sm" onClick={() => navigate("Screening History")}>
                    Open history
                  </button>
                </div>
              }
            />
          </Card>
        </div>
      );
    }

    const review = result.risk_assessment;

    return (
      <div className="page">
        <header className="page-head">
          <div>
            <span className="eyebrow">SCREENING RESULTS</span>
            <h1>{result.file_name || "Screening report"}</h1>
            <p>
              {result.document_type || "Identity Document"} · screened{" "}
              {formatDateTime(result.created_at)} · record #{result.id}
            </p>
          </div>

          <div className="page-actions">
            <button
              className="btn btn-secondary"
              onClick={() => {
                setReportId(String(result.id));
                setReportDetail(result);
                navigate("Reports");
              }}
            >
              <FileText size={16} /> Report
            </button>
            <button
              className="btn btn-danger-ghost"
              onClick={() => setDeleteTarget({ id: result.id, file_name: result.file_name })}
            >
              <Trash2 size={16} /> Delete
            </button>
          </div>
        </header>

        <div className="result-summary">
          <div className="summary-item">
            <span>Status</span>
            <Badge tone={statusTone(result.status)}>{result.status}</Badge>
          </div>
          <div className="summary-item">
            <span>Review priority</span>
            <Badge tone={review ? reviewTone(review.level) : "neutral"}>
              {review ? `${reviewLabel(review.level)} · ${review.score ?? "—"}/100` : "Not available"}
            </Badge>
          </div>
          <div className="summary-item">
            <span>Tampering indicators</span>
            <Badge tone={result.tampering ? assessmentTone(result.tampering.assessment) : "neutral"}>
              {result.tampering ? assessmentLabel(result.tampering.assessment) : "Not run"}
            </Badge>
          </div>
          <div className="summary-item">
            <span>Attack indicator</span>
            <Badge tone={attackTone(result.attack_indicator)}>
              {attackLabel(result.attack_indicator)}
            </Badge>
          </div>
          <div className="summary-item">
            <span>File</span>
            <strong className="summary-value">
              {result.file_type || "image"} · {formatBytes(result.file_size)}
            </strong>
          </div>
        </div>

        <div className="grid grid-results">
          <Card title="Document" subtitle="Preview of the screened file" icon={FileText}>
            {previewUrl && result.id ? (
              <div className="document-preview">
                <img src={previewUrl} alt="Screened document preview" />
              </div>
            ) : (
              <div className="document-placeholder">
                <FileSearch size={26} />
                <strong>Preview unavailable</strong>
                <p>
                  No stored image is available for this record. Open the
                  original file to compare it with these findings.
                </p>
              </div>
            )}

            {result.remarks && (
              <Note tone="warning" icon={AlertTriangle}>
                {result.remarks}
              </Note>
            )}
          </Card>

          <Card title="Module status" subtitle="What ran for this screening" icon={Cpu}>
            <ul className="module-list">
              <li className="module-row">
                <span className="module-icon">
                  <ScanLine size={17} />
                </span>
                <span className="module-text">
                  <strong>OCR extraction</strong>
                  <small>Fields and raw text</small>
                </span>
                <Badge tone={result.ocr ? "success" : "neutral"}>
                  {result.ocr ? "Completed" : "Not run"}
                </Badge>
              </li>
              <li className="module-row">
                <span className="module-icon">
                  <ShieldAlert size={17} />
                </span>
                <span className="module-text">
                  <strong>Tampering indicators</strong>
                  <small>Measurable image signals</small>
                </span>
                <Badge tone={result.tampering ? "success" : "neutral"}>
                  {result.tampering ? "Completed" : "Not run"}
                </Badge>
              </li>
              <li className="module-row">
                <span className="module-icon">
                  <Cpu size={17} />
                </span>
                <span className="module-text">
                  <strong>Attack indicator</strong>
                  <small>Experimental ONNX model</small>
                </span>
                <Badge tone={attackTone(result.attack_indicator)}>
                  {attackLabel(result.attack_indicator)}
                </Badge>
              </li>
              <li className="module-row">
                <span className="module-icon">
                  <FileCheck2 size={17} />
                </span>
                <span className="module-text">
                  <strong>Review priority</strong>
                  <small>Rule-based triage</small>
                </span>
                <Badge tone={review ? "success" : "neutral"}>
                  {review ? `${review.score ?? "—"}/100` : "Not run"}
                </Badge>
              </li>
              <li className="module-row is-planned">
                <span className="module-icon">
                  <Globe size={17} />
                </span>
                <span className="module-text">
                  <strong>Issuer verification</strong>
                  <small>Not implemented</small>
                </span>
                <Badge tone="neutral">Future scope</Badge>
              </li>
              <li className="module-row is-planned">
                <span className="module-icon">
                  <ScanFace size={17} />
                </span>
                <span className="module-text">
                  <strong>Face match / liveness</strong>
                  <small>Not implemented</small>
                </span>
                <Badge tone="neutral">Future scope</Badge>
              </li>
            </ul>

            <Note tone="info" icon={ShieldCheck}>
              No module issues an authenticity verdict. Compare every finding
              with the issuing authority's record.
            </Note>
          </Card>
        </div>

        <div className="grid grid-two">
          <Card title="Review priority" subtitle="Why this document is in the queue" icon={ShieldAlert}>
            <ReviewGauge score={review?.score ?? null} />
            <ReviewPriorityCard assessment={review} />
          </Card>

          <Card title="Tampering evidence" subtitle="Measured indicators, not proof" icon={Activity}>
            {result.tampering ? (
              <>
                <div className="kv-grid">
                  {[
                    ["Assessment", assessmentLabel(result.tampering.assessment)],
                    [
                      "Noise level",
                      typeof result.tampering.details?.indicators?.noise_level === "number"
                        ? result.tampering.details.indicators.noise_level.toFixed(2)
                        : "—"
                    ],
                    [
                      "JPEG blockiness",
                      typeof result.tampering.details?.indicators?.blockiness === "number"
                        ? result.tampering.details.indicators.blockiness.toFixed(2)
                        : "—"
                    ],
                    [
                      "ELA max block score",
                      typeof result.tampering.details?.indicators?.ela_max_block_score === "number"
                        ? result.tampering.details.indicators.ela_max_block_score.toFixed(2)
                        : "—"
                    ],
                    [
                      "Local anomaly regions",
                      result.tampering.details?.indicators?.local_anomaly_count ?? "—"
                    ],
                    [
                      "Edge density",
                      typeof result.tampering.details?.indicators?.edge_density === "number"
                        ? result.tampering.details.indicators.edge_density.toFixed(2)
                        : "—"
                    ]
                  ].map(([label, value]) => (
                    <div className="kv" key={label}>
                      <span>{label}</span>
                      <strong>{value}</strong>
                    </div>
                  ))}
                </div>

                {result.tampering.details?.warnings?.length > 0 && (
                  <ul className="bullet-list">
                    {result.tampering.details.warnings.map((warning, index) => (
                      <li key={index}>{warning}</li>
                    ))}
                  </ul>
                )}

                <Note tone="info" icon={Info}>
                  {result.notices?.tampering}
                </Note>
              </>
            ) : (
              <EmptyState
                icon={AlertTriangle}
                title="Tampering analysis unavailable"
                description="This screening has no stored tampering result. Check the remarks and re-run the screening."
              />
            )}
          </Card>
        </div>

        <ScreeningFindings result={result} />
      </div>
    );
  }

  /* Page: OCR Extraction ---------------------------------------------- */

  function renderOcr() {
    const ocr = result?.ocr;
    const parsed = ocr?.extracted_fields;
    const fields = parsed?.fields ? Object.values(parsed.fields) : [];
    const missing = parsed?.missing || [];

    return (
      <div className="page">
        <header className="page-head">
          <div>
            <span className="eyebrow">OCR EXTRACTION</span>
            <h1>Extracted document fields</h1>
            <p>
              Text and structured fields read by Tesseract during the selected
              screening. Absence of a field is not evidence of forgery.
            </p>
          </div>

          <div className="page-actions">
            <button className="btn btn-secondary" onClick={() => navigate("Screening History")}>
              <History size={16} /> Choose record
            </button>
          </div>
        </header>

        <div className="grid grid-two">
          <Card title="Source" subtitle="Screen a document to extract text" icon={UploadCloud}>
            <UploadDropzone
              file={documentFile}
              previewUrl={previewUrl}
              onSelect={selectFile}
              onClear={clearFile}
              disabled={scanning}
            />

            <button
              className="btn btn-primary btn-block"
              disabled={!documentFile || scanning}
              onClick={runScreening}
            >
              {scanning ? <Spinner label="Extracting…" /> : "Run screening"}
            </button>

            <Note tone="info" icon={Info}>
              OCR runs as part of the full screening, and the result is saved to
              your history.
            </Note>
          </Card>

          <Card
            title={result?.file_name || "No record selected"}
            subtitle="Structured data from the last OCR result"
            icon={ScanLine}
          >
            {!ocr && (
              <EmptyState
                icon={ScanLine}
                title="No OCR result selected"
                description="Screen a document or open a saved record to view its extracted fields."
              />
            )}

            {ocr && fields.length === 0 && missing.length === 0 && (
              <Note tone="warning" icon={AlertTriangle}>
                OCR returned no fields for this document.
              </Note>
            )}

            {ocr && (fields.length > 0 || missing.length > 0) && (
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
                    {missing.map(name => (
                      <tr key={`missing-${name}`} className="row-muted">
                        <td className="cell-strong">{name}</td>
                        <td colSpan={2}>Not found in the extracted text</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {ocr && typeof ocr.confidence_score === "number" && (
              <p className="muted small">
                Mean OCR confidence: {ocr.confidence_score.toFixed(1)} / 100
              </p>
            )}

            {ocr?.extracted_text && (
              <details className="disclosure">
                <summary>Raw OCR text</summary>
                <pre>{ocr.extracted_text}</pre>
              </details>
            )}

            {ocr && <Note tone="info" icon={Info}>{result.notices?.ocr}</Note>}
          </Card>
        </div>
      </div>
    );
  }

  /* Page: Fraud & Risk Intelligence ----------------------------------- */

  function renderRisk() {
    const review = result?.risk_assessment;
    const weights = review?.weights;
    const priorityQueue = records
      .filter(record => record.review_level === "high" || record.review_level === "medium")
      .slice(0, 4);

    return (
      <div className="page">
        <header className="page-head">
          <div>
            <span className="eyebrow">FRAUD &amp; RISK INTELLIGENCE</span>
            <h1>Review-priority triage</h1>
            <p>
              A transparent rule engine ranks documents for human review from
              the modules that actually ran. It is not a fraud probability.
            </p>
          </div>

          <div className="page-actions">
            <button className="btn btn-secondary" onClick={() => navigate("Screening History")}>
              <History size={16} /> Choose record
            </button>
          </div>
        </header>

        <Note tone="warning" icon={AlertTriangle}>
          <strong>Not a fraud score.</strong> Review priority is the sum of fixed
          rule weights for the evidence available. A high value means “review
          first”, not “forged”; a low value is not a clearance.
        </Note>

        <div className="stat-grid">
          <StatCard
            label="High priority"
            value={stats?.high_review ?? 0}
            note="Score 60–100"
            icon={ShieldAlert}
            tone="red"
          />
          <StatCard
            label="Medium priority"
            value={stats?.medium_review ?? 0}
            note="Score 25–59"
            icon={Clock}
            tone="amber"
          />
          <StatCard
            label="Low priority"
            value={stats?.low_review ?? 0}
            note="Score 0–24, still not a clearance"
            icon={CheckCircle2}
            tone="green"
          />
          <StatCard
            label="Average review score"
            value={stats?.average_review_score ?? "—"}
            note="Mean of saved rule-based scores"
            icon={BarChart3}
            tone="blue"
          />
        </div>

        <div className="grid grid-two">
          <Card title="Distribution" subtitle="All saved screenings" icon={BarChart3}>
            <ReviewDistribution stats={stats} />
            <div className="kv-grid kv-grid-2">
              <div className="kv">
                <span>Attack indicator at/above threshold</span>
                <strong>{stats?.attack_above_threshold ?? 0}</strong>
              </div>
              <div className="kv">
                <span>Attack indicator computed</span>
                <strong>{stats?.attack_available ?? 0}</strong>
              </div>
            </div>

            <div>
              <p className="mini-label">Level thresholds</p>
              <ul className="kv-list">
                <li>
                  <span>
                    <i className="dot dot-low" /> Low review priority
                  </span>
                  <strong>0 – 24</strong>
                </li>
                <li>
                  <span>
                    <i className="dot dot-medium" /> Medium review priority
                  </span>
                  <strong>25 – 59</strong>
                </li>
                <li>
                  <span>
                    <i className="dot dot-high" /> High review priority
                  </span>
                  <strong>60 – 100</strong>
                </li>
              </ul>
            </div>

            {priorityQueue.length > 0 && (
              <div>
                <p className="mini-label">Next in the queue</p>
                <ul className="kv-list">
                  {priorityQueue.map(record => (
                    <li key={record.id}>
                      <span className="queue-name">{record.file_name || `#${record.id}`}</span>
                      <button className="link-btn" onClick={() => openRecord(record)}>
                        {reviewLabel(record.review_level)} · {record.review_score ?? "—"}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <p className="muted small">
              Every screening stores the exact weights used, so an older record
              keeps the triage that produced it.
            </p>
          </Card>

          <Card
            title={result ? result.file_name : "No record selected"}
            subtitle="Breakdown for the selected screening"
            icon={ShieldAlert}
          >
            {!review ? (
              <EmptyState
                icon={ShieldAlert}
                title="No review assessment"
                description="Open a screening from history to see its stored review priority and the rules that contributed."
                action={
                  <button className="btn btn-secondary btn-sm" onClick={() => navigate("Screening History")}>
                    Open history
                  </button>
                }
              />
            ) : (
              <div className="risk-selected">
                <ReviewGauge score={review.score} />
                <ReviewPriorityCard assessment={review} />
              </div>
            )}
          </Card>
        </div>

        <Card
          title="Published rule weights"
          subtitle="Every contribution is visible and auditable"
          icon={FileText}
        >
          {weights ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Signal</th>
                    <th>Condition</th>
                    <th>Points</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(weights).map(([key, value]) => (
                    <tr key={key}>
                      <td className="cell-strong">
                        {key === "maximum_score"
                          ? "Maximum score (cap)"
                          : key
                              .replace(/^tampering_/, "Tampering: ")
                              .replace(/^attack_/, "Attack indicator: ")
                              .replace(/^ocr_/, "OCR: ")
                              .replace(/_/g, " ")}
                      </td>
                      <td>
                        {key === "maximum_score"
                          ? "Score is capped at this value"
                          : key.startsWith("tampering_")
                            ? "Tampering assessment is this state"
                            : key.startsWith("attack_")
                              ? "Attack indicator is this state"
                              : key === "ocr_ok"
                                ? "Text extracted and parsed"
                                : key === "ocr_no_text"
                                  ? "No readable text found"
                                  : "OCR did not complete"}
                      </td>
                      <td>{key === "maximum_score" ? value : `+${value}`}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="muted small">
              Rule weights are stored with each screening. Open a record to see
              the exact values used.
            </p>
          )}

          <Note tone="info" icon={Info}>
            A module that produced no result adds an “unknown” contribution
            instead of silently improving or worsening the score. Decisions rest
            with a qualified reviewer.
          </Note>
        </Card>
      </div>
    );
  }

  /* Page: Screening History ------------------------------------------- */

  function renderHistory() {
    return (
      <div className="page">
        <header className="page-head">
          <div>
            <span className="eyebrow">SCREENING HISTORY</span>
            <h1>Saved screenings</h1>
            <p>
              Every record belongs to your account and stores the module outputs
              and review priority saved at screening time.
            </p>
          </div>

          <div className="page-actions">
            <button
              className="btn btn-secondary"
              onClick={() => refreshData()}
              disabled={refreshing}
            >
              {refreshing ? <Spinner label="Refreshing" /> : <><RefreshCw size={16} /> Refresh</>}
            </button>
            <button className="btn btn-primary" onClick={() => navigate("Document Screening")}>
              <Plus size={16} /> New screening
            </button>
          </div>
        </header>

        <Card>
          <div className="toolbar">
            <div className="search-field">
              <Search size={16} />
              <input
                value={search}
                onChange={event => setSearch(event.target.value)}
                placeholder="Search by file name, type or status"
                aria-label="Search screenings"
              />
              {search && (
                <button className="icon-btn" aria-label="Clear search" onClick={() => setSearch("")}>
                  <X size={14} />
                </button>
              )}
            </div>

            <label className="filter-field">
              <span>Status</span>
              <select value={statusFilter} onChange={event => setStatusFilter(event.target.value)}>
                <option value="all">All</option>
                <option value="Completed">Completed</option>
                <option value="Failed">Failed</option>
              </select>
            </label>

            <label className="filter-field">
              <span>Review</span>
              <select value={reviewFilter} onChange={event => setReviewFilter(event.target.value)}>
                <option value="all">All</option>
                <option value="high">High</option>
                <option value="medium">Medium</option>
                <option value="low">Low</option>
                <option value="unavailable">Not available</option>
              </select>
            </label>

            <span className="toolbar-count">
              {filteredRecords.length} of {records.length} records
            </span>
          </div>

          {dataLoading ? (
            <Skeleton rows={6} />
          ) : filteredRecords.length === 0 ? (
            <EmptyState
              icon={History}
              title={records.length === 0 ? "No screenings saved" : "No records match these filters"}
              description={
                records.length === 0
                  ? "Run your first screening to build a review history."
                  : "Adjust the search or filters to see more records."
              }
              action={
                records.length === 0 ? (
                  <button className="btn btn-primary btn-sm" onClick={() => navigate("Document Screening")}>
                    Screen a document
                  </button>
                ) : (
                  <button
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      setSearch("");
                      setStatusFilter("all");
                      setReviewFilter("all");
                    }}
                  >
                    Clear filters
                  </button>
                )
              }
            />
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Document</th>
                    <th>Type</th>
                    <th>Date</th>
                    <th>Review priority</th>
                    <th>Status</th>
                    <th className="cell-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredRecords.map(record => (
                    <tr key={record.id}>
                      <td>
                        <button className="table-link" onClick={() => openRecord(record)}>
                          {record.file_name || `Screening #${record.id}`}
                        </button>
                        <small className="cell-sub">Record #{record.id}</small>
                      </td>
                      <td>{record.document_type || "Identity Document"}</td>
                      <td className="nowrap">{formatDateTime(record.created_at)}</td>
                      <td>
                        {record.review_level ? (
                          <Badge tone={reviewTone(record.review_level)}>
                            {reviewLabel(record.review_level)}
                            {typeof record.review_score === "number"
                              ? ` · ${record.review_score}`
                              : ""}
                          </Badge>
                        ) : (
                          <span className="muted">—</span>
                        )}
                      </td>
                      <td>
                        <Badge tone={statusTone(record.status)}>{record.status}</Badge>
                      </td>
                      <td className="cell-right">
                        <div className="row-actions">
                          <button className="btn btn-ghost btn-sm" onClick={() => openRecord(record)}>
                            <ArrowUpRight size={14} /> Open
                          </button>
                          <button
                            className="icon-btn danger-icon"
                            aria-label={`Delete ${record.file_name || "screening"}`}
                            onClick={() =>
                              setDeleteTarget({ id: record.id, file_name: record.file_name })
                            }
                          >
                            <Trash2 size={15} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>
    );
  }

  /* Page: Reports ------------------------------------------------------ */

  function reportDetailRows(detail) {
    const review = detail.risk_assessment;
    return [
      ["File name", detail.file_name || "—"],
      ["Document type", detail.document_type || "—"],
      ["Screening status", detail.status],
      ["Screened at", formatDateTime(detail.created_at)],
      ["Tampering assessment", detail.tampering ? assessmentLabel(detail.tampering.assessment) : "Not run"],
      [
        "Attack indicator",
        detail.attack_indicator
          ? `${attackLabel(detail.attack_indicator)}${
              typeof detail.attack_indicator.score === "number"
                ? ` · score ${detail.attack_indicator.score.toFixed(4)}`
                : ""
            }`
          : "Not run"
      ],
      [
        "Review priority",
        review ? `${reviewLabel(review.level)} · ${review.score ?? "—"}/100` : "Not available"
      ],
      [
        "OCR mean confidence",
        typeof detail.ocr?.confidence_score === "number"
          ? `${detail.ocr.confidence_score.toFixed(1)} / 100`
          : "—"
      ]
    ];
  }

  function exportSummaryCsv() {
    if (!stats) return;

    const header = [
      "Report",
      "IdentityGuard AI screening summary",
      `Generated ${new Date().toISOString()}`
    ];
    const totals = [
      ["Total screenings", stats.total],
      ["Completed", stats.completed],
      ["Failed", stats.failed],
      ["High review priority", stats.high_review],
      ["Medium review priority", stats.medium_review],
      ["Low review priority", stats.low_review],
      ["Potential tampering anomalies", stats.potential_anomalies],
      ["Attack indicator at/above threshold", stats.attack_above_threshold],
      ["Average review score", stats.average_review_score ?? "n/a"]
    ];

    const table = [
      [],
      ["ID", "File", "Document type", "Status", "Review level", "Review score", "Screened at"],
      ...records.map(record => [
        record.id,
        record.file_name || "",
        record.document_type || "",
        record.status,
        record.review_level || "",
        record.review_score ?? "",
        record.created_at || ""
      ])
    ];

    downloadFile(
      `identityguard-summary-${new Date().toISOString().slice(0, 10)}.csv`,
      toCsv([header, [], ["Metric", "Value"], ...totals, ...table]),
      "text/csv;charset=utf-8"
    );
  }

  function exportReportJson() {
    if (!reportDetail) return;
    downloadFile(
      `identityguard-screening-${reportDetail.id}.json`,
      JSON.stringify(reportDetail, null, 2),
      "application/json"
    );
  }

  function renderReports() {
    const detail = reportDetail;
    const review = detail?.risk_assessment;

    return (
      <div className="page">
        <header className="page-head">
          <div>
            <span className="eyebrow">REPORTS</span>
            <h1>Screening reports</h1>
            <p>
              Build a printable report from a stored screening, or export a
              summary of your saved records. Only persisted data is included.
            </p>
          </div>
        </header>

        <Card className="no-print" title="Report builder" subtitle="Select a screening" icon={FileText}>
          <div className="report-controls">
            <label className="field">
              <span>Report type</span>
              <div className="input">
                <FileCheck2 size={16} />
                <select value={reportMode} onChange={event => setReportMode(event.target.value)}>
                  <option value="screening">Individual screening report</option>
                  <option value="summary">Screening summary</option>
                </select>
              </div>
            </label>

            {reportMode === "screening" ? (
              <label className="field">
                <span>Screening</span>
                <div className="input">
                  <Search size={16} />
                  <select value={reportId} onChange={event => loadReport(event.target.value)}>
                    <option value="">Select a record…</option>
                    {records.map(record => (
                      <option key={record.id} value={record.id}>
                        #{record.id} · {record.file_name || "Document"} ·{" "}
                        {formatDate(record.created_at)}
                      </option>
                    ))}
                  </select>
                </div>
              </label>
            ) : null}

            <div className="report-buttons">
              {reportMode === "screening" ? (
                <>
                  <button
                    className="btn btn-secondary"
                    onClick={() => window.print()}
                    disabled={!detail}
                  >
                    <Printer size={16} /> Print / save PDF
                  </button>
                  <button
                    className="btn btn-secondary"
                    onClick={exportReportJson}
                    disabled={!detail}
                  >
                    <Download size={16} /> JSON
                  </button>
                </>
              ) : (
                <button className="btn btn-secondary" onClick={exportSummaryCsv} disabled={!stats}>
                  <Download size={16} /> Summary CSV
                </button>
              )}
            </div>
          </div>
        </Card>

        {reportMode === "screening" ? (
          reportLoading ? (
            <Card className="no-print">
              <Skeleton rows={6} />
            </Card>
          ) : !detail ? (
            <Card className="no-print">
              <EmptyState
                icon={FileText}
                title="Choose a screening"
                description="Select a stored screening above to build its report."
              />
            </Card>
          ) : (
            <article className="report-paper">
              <header className="report-head">
                <div className="report-brand">
                  <span className="brand-mark">
                    <ShieldCheck size={18} />
                  </span>
                  IdentityGuard <em>AI</em>
                </div>
                <div className="report-meta">
                  <strong>Screening report</strong>
                  <span>Record #{detail.id}</span>
                  <span>Generated {formatDateTime(new Date().toISOString())}</span>
                </div>
              </header>

              <h2 className="report-title">{detail.file_name || "Screening"}</h2>
              <p className="report-lede">
                Analysis results for {detail.document_type || "an identity document"}.
                This report supports a human reviewer; it does not certify the
                document as genuine or forged.
              </p>

              <h3>Record details</h3>
              <table className="report-table">
                <tbody>
                  {reportDetailRows(detail).map(([label, value]) => (
                    <tr key={label}>
                      <th>{label}</th>
                      <td>{value}</td>
                    </tr>
                  ))}
                </tbody>
              </table>

              {detail.ocr?.extracted_fields?.fields && (
                <>
                  <h3>Extracted fields</h3>
                  <table className="report-table">
                    <thead>
                      <tr>
                        <th>Field</th>
                        <th>Value</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.values(detail.ocr.extracted_fields.fields).map(field => (
                        <tr key={field.name}>
                          <th>{field.label || field.name}</th>
                          <td>{field.value}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}

              <h3>Review priority</h3>
              <p className="report-review">
                <strong>{review ? reviewLabel(review.level) : "Not available"}</strong>
                {review ? ` · ${review.score ?? "—"} / 100` : ""}
              </p>

              {review?.components?.length > 0 && (
                <table className="report-table">
                  <thead>
                    <tr>
                      <th>Signal</th>
                      <th>Status</th>
                      <th>Points</th>
                    </tr>
                  </thead>
                  <tbody>
                    {review.components.map(component => (
                      <tr key={component.name}>
                        <th>{String(component.name).replace(/_/g, " ")}</th>
                        <td>{String(component.status).replace(/_/g, " ")}</td>
                        <td>+{component.contribution}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}

              {review?.findings?.length > 0 && (
                <>
                  <h3>Findings</h3>
                  <ul className="report-list">
                    {review.findings.map((finding, index) => (
                      <li key={index}>{finding}</li>
                    ))}
                  </ul>
                </>
              )}

              {review?.recommendation && (
                <>
                  <h3>Recommendation</h3>
                  <p>{review.recommendation}</p>
                </>
              )}

              <footer className="report-foot">
                <strong>Important</strong>
                <p>
                  {review?.notice ||
                    "Review priority is rule-based triage, not a fraud probability. No module in this system issues an authenticity verdict. Verify every document against the issuing authority."}
                </p>
                <p>
                  Experimental attack indicator validation: sensitivity 28.1%,
                  specificity 95.8%. Issuer verification, face matching and
                  liveness detection are not implemented.
                </p>
              </footer>
            </article>
          )
        ) : (
          <article className="report-paper">
            <header className="report-head">
              <div className="report-brand">
                <span className="brand-mark">
                  <ShieldCheck size={18} />
                </span>
                IdentityGuard <em>AI</em>
              </div>
              <div className="report-meta">
                <strong>Screening summary</strong>
                <span>{profile.name || "Operator"}</span>
                <span>Generated {formatDateTime(new Date().toISOString())}</span>
              </div>
            </header>

            <h2 className="report-title">Screening activity summary</h2>
            <p className="report-lede">
              All figures below are computed from the screenings saved in your
              account. Nothing is estimated.
            </p>

            <div className="report-stats">
              {[
                ["Total screenings", stats?.total ?? 0],
                ["Completed", stats?.completed ?? 0],
                ["Failed", stats?.failed ?? 0],
                ["High review priority", stats?.high_review ?? 0],
                ["Medium review priority", stats?.medium_review ?? 0],
                ["Low review priority", stats?.low_review ?? 0],
                ["Potential anomalies", stats?.potential_anomalies ?? 0],
                ["Attack indicator at/above threshold", stats?.attack_above_threshold ?? 0]
              ].map(([label, value]) => (
                <div key={label}>
                  <span>{label}</span>
                  <strong>{value}</strong>
                </div>
              ))}
            </div>

            <h3>Records</h3>
            <table className="report-table report-table-compact">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Document</th>
                  <th>Status</th>
                  <th>Review</th>
                  <th>Screened</th>
                </tr>
              </thead>
              <tbody>
                {records.map(record => (
                  <tr key={record.id}>
                    <td>{record.id}</td>
                    <th>{record.file_name || "Document"}</th>
                    <td>{record.status}</td>
                    <td>
                      {record.review_level
                        ? `${reviewLabel(record.review_level)} (${record.review_score ?? "—"})`
                        : "—"}
                    </td>
                    <td>{formatDate(record.created_at)}</td>
                  </tr>
                ))}
                {records.length === 0 && (
                  <tr>
                    <td colSpan={5}>No screenings saved.</td>
                  </tr>
                )}
              </tbody>
            </table>

            <footer className="report-foot">
              <strong>Important</strong>
              <p>
                Review priority is rule-based triage, not a fraud probability. No
                module issues an authenticity verdict. Verify every document
                against the issuing authority.
              </p>
            </footer>
          </article>
        )}
      </div>
    );
  }

  /* Page: Face Verification ------------------------------------------- */

  function renderFace() {
    return (
      <div className="page">
        <header className="page-head">
          <div>
            <span className="eyebrow">FUTURE SCOPE</span>
            <h1>Face verification &amp; liveness</h1>
            <p>
              Not implemented in this installation. The page documents the
              intended scope so it is not mistaken for a working capability.
            </p>
          </div>
        </header>

        <div className="grid grid-two">
          <Card title="What is implemented today" subtitle="Document screening only" icon={CheckCircle2}>
            <ul className="bullet-list">
              <li>Image validation and preprocessing for uploaded documents.</li>
              <li>OCR text extraction with structured field parsing.</li>
              <li>Tampering indicators and an experimental attack indicator.</li>
              <li>Explainable review-priority triage stored per screening.</li>
            </ul>

            <Note tone="info" icon={Info}>
              Face comparison, selfie capture and liveness checks are not part of
              the current backend or model.
            </Note>
          </Card>

          <Card title="Planned capability" subtitle="Requires a separately validated model" icon={ScanFace}>
            <ul className="bullet-list">
              <li>Face detection and embedding comparison between document photo and selfie.</li>
              <li>Passive liveness and presentation-attack detection.</li>
              <li>Calibrated thresholds with documented false-match rates.</li>
              <li>Consent, retention and deletion rules for biometric data.</li>
            </ul>

            <Note tone="warning" icon={AlertTriangle}>
              No similarity score is displayed here because none is produced.
              Showing a placeholder score would misrepresent the system's
              capability.
            </Note>
          </Card>
        </div>
      </div>
    );
  }

  /* Page: Profile ------------------------------------------------------ */

  function renderProfile() {
    return (
      <div className="page">
        <header className="page-head">
          <div>
            <span className="eyebrow">ACCOUNT</span>
            <h1>{profile.name || "Operator"}</h1>
            <p>{profile.email}</p>
          </div>
        </header>

        <div className="grid grid-two">
          <Card title="Profile details" subtitle="Stored in the local database" icon={User}>
            <form onSubmit={saveProfile}>
              <label className="field">
                <span>Full name</span>
                <div className="input">
                  <User size={16} />
                  <input
                    value={profileDraft.name}
                    onChange={event =>
                      setProfileDraft({ ...profileDraft, name: event.target.value })
                    }
                    maxLength={100}
                    required
                  />
                </div>
              </label>

              <label className="field">
                <span>Email address</span>
                <div className="input">
                  <Mail size={16} />
                  <input value={profileDraft.email} readOnly />
                </div>
                <small className="muted">The registered email cannot be changed here.</small>
              </label>

              <label className="field">
                <span>Phone</span>
                <div className="input">
                  <User size={16} />
                  <input
                    value={profileDraft.phone}
                    onChange={event =>
                      setProfileDraft({ ...profileDraft, phone: event.target.value })
                    }
                    type="tel"
                    maxLength={20}
                    placeholder="Optional"
                  />
                </div>
              </label>

              <label className="field">
                <span>Organization</span>
                <div className="input">
                  <Globe size={16} />
                  <input
                    value={profileDraft.organization}
                    onChange={event =>
                      setProfileDraft({ ...profileDraft, organization: event.target.value })
                    }
                    maxLength={150}
                    placeholder="Optional"
                  />
                </div>
              </label>

              <div className="button-row">
                <button className="btn btn-primary" type="submit" disabled={profileSaving}>
                  {profileSaving ? <Spinner label="Saving" /> : "Save changes"}
                </button>
                <button
                  className="btn btn-secondary"
                  type="button"
                  disabled={profileSaving}
                  onClick={() => setProfileDraft({ ...profile })}
                >
                  Reset
                </button>
              </div>
            </form>
          </Card>

          <div className="stack">
            <Card title="Account overview" subtitle="Session and storage" icon={ShieldCheck}>
              <ul className="kv-list">
                <li>
                  <span>Member since</span>
                  <strong>{profile.joined || "—"}</strong>
                </li>
                <li>
                  <span>Authentication</span>
                  <strong>JWT session</strong>
                </li>
                <li>
                  <span>Profile storage</span>
                  <strong>SQLite (local)</strong>
                </li>
                <li>
                  <span>Saved screenings</span>
                  <strong>{stats?.total ?? records.length}</strong>
                </li>
              </ul>
            </Card>

            <Card title="Session" subtitle="End your current session" icon={Lock}>
              <p className="muted small">
                Signing out clears the local session token. Saved screenings and
                your profile remain in the database.
              </p>
              <button className="btn btn-secondary btn-block" onClick={() => setLogoutOpen(true)}>
                <LogOut size={16} /> Sign out
              </button>
            </Card>
          </div>
        </div>
      </div>
    );
  }

  /* Page: Settings ----------------------------------------------------- */

  function renderSettings() {
    return (
      <div className="page">
        <header className="page-head">
          <div>
            <span className="eyebrow">SETTINGS</span>
            <h1>Workspace settings</h1>
            <p>Interface and backend connection for this local installation.</p>
          </div>
        </header>

        <div className="grid grid-two">
          <Card title="Interface" subtitle="Display preferences" icon={Settings}>
            <div className="setting-row">
              <div>
                <strong>Interface animations</strong>
                <small>Transitions on panels and charts</small>
              </div>
              <button
                className={`switch ${animations ? "on" : ""}`}
                role="switch"
                aria-checked={animations}
                aria-label="Interface animations"
                onClick={() => setAnimations(!animations)}
              >
                <span />
              </button>
            </div>

            <div className="setting-row">
              <div>
                <strong>Application version</strong>
                <small>Frontend 1.2.0 · API 1.1.0</small>
              </div>
              <Badge tone="neutral">v1.2.0</Badge>
            </div>

            <div className="setting-row">
              <div>
                <strong>Signed in as</strong>
                <small>{profile.email}</small>
              </div>
              <button className="btn btn-secondary btn-sm" onClick={() => navigate("My Profile")}>
                Manage profile
              </button>
            </div>

            <div className="setting-row">
              <div>
                <strong>Clear this session's selection</strong>
                <small>Removes the selected file and open result only</small>
              </div>
              <button
                className="btn btn-secondary btn-sm"
                onClick={() => {
                  clearFile();
                  setResult(null);
                  notify("Selected file and open result cleared. Saved screenings remain.", "info");
                }}
              >
                Clear
              </button>
            </div>
          </Card>

          <Card title="Backend connection" subtitle="FastAPI service health" icon={Database}>
            <div className="setting-row">
              <div>
                <strong>API base</strong>
                <small>Same-origin proxy to the FastAPI backend</small>
              </div>
              <code>/api</code>
            </div>

            <div className="setting-row">
              <div>
                <strong>Connection status</strong>
                <small>Checked against /health</small>
              </div>
              <Badge tone={backendStatus === "Online" ? "success" : "warning"}>
                {backendStatus}
              </Badge>
            </div>

            <button className="btn btn-secondary btn-block" onClick={checkBackend}>
              <RefreshCw size={16} /> Test connection
            </button>

            <Note tone="info" icon={Info}>
              In development, Vite proxies <code>/api</code> and <code>/auth</code>{" "}
              to <code>127.0.0.1:8000</code>. Set <code>VITE_BACKEND_ORIGIN</code>{" "}
              or <code>VITE_API_URL</code> to change it.
            </Note>
          </Card>
        </div>
      </div>
    );
  }

  /* Shell ------------------------------------------------------------- */

  if (authLoading) {
    return (
      <div className="boot-screen">
        <span className="brand-mark brand-mark-lg">
          <ShieldCheck size={26} />
        </span>
        <Spinner label="Checking your session" />
      </div>
    );
  }

  if (!loggedIn) {
    return <AuthScreen onLogin={applyUser} message={authMessage} />;
  }

  const currentPage =
    page === "Dashboard"
      ? renderDashboard()
      : page === "Document Screening"
        ? renderScreening()
        : page === "Screening Results"
          ? renderResults()
          : page === "OCR Extraction"
            ? renderOcr()
            : page === "Fraud & Risk Intelligence"
              ? renderRisk()
              : page === "Screening History"
                ? renderHistory()
                : page === "Reports"
                  ? renderReports()
                  : page === "Face Verification"
                    ? renderFace()
                    : page === "My Profile"
                      ? renderProfile()
                      : renderSettings();

  return (
    <div className={`app-shell ${animations ? "" : "no-anim"}`}>
      {sidebarOpen && (
        <div className="sidebar-scrim" onClick={() => setSidebarOpen(false)} />
      )}

      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="sidebar-brand">
          <span className="brand-mark">
            <ShieldCheck size={20} />
          </span>
          <span className="brand-name">
            IdentityGuard <em>AI</em>
          </span>
        </div>

        <nav className="sidebar-nav" aria-label="Primary">
          {NAV_SECTIONS.map(section => (
            <div className="nav-section" key={section.label}>
              <p className="nav-label">{section.label}</p>
              {section.items.map(item => {
                const Icon = item.icon;
                return (
                  <button
                    key={item.name}
                    className={`nav-item ${page === item.name ? "active" : ""}`}
                    onClick={() => navigate(item.name)}
                    aria-current={page === item.name ? "page" : undefined}
                  >
                    <Icon size={17} />
                    <span>{item.name}</span>
                    {item.name === "Face Verification" && (
                      <span className="nav-tag">Future</span>
                    )}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="sidebar-foot">
          <div className="sidebar-note">
            <ShieldAlert size={16} />
            <p>
              Review support only. No authenticity verdict is produced.
            </p>
          </div>
          <button className="nav-item" onClick={() => setLogoutOpen(true)}>
            <LogOut size={17} />
            <span>Sign out</span>
          </button>
          <small>IdentityGuard AI · v1.2.0</small>
        </div>
      </aside>

      <div className="app-main">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="icon-btn menu-btn"
              aria-label="Open navigation"
              onClick={() => setSidebarOpen(true)}
            >
              <Menu size={18} />
            </button>

            <nav className="breadcrumb" aria-label="Breadcrumb">
              <span>Workspace</span>
              <ChevronRight size={13} />
              <strong>{page}</strong>
            </nav>
          </div>

          <div className="topbar-right">
            <span className={`status-pill ${backendStatus === "Online" ? "online" : ""}`}>
              <i />
              {backendStatus === "Online" ? "API online" : `API ${backendStatus.toLowerCase()}`}
            </span>

            <div className="profile-wrap" ref={profileMenuRef}>
              <button
                className="profile-trigger"
                aria-expanded={profileOpen}
                onClick={() => setProfileOpen(!profileOpen)}
              >
                <span className="avatar">{initials(profile.name)}</span>
                <span className="profile-text">
                  <strong>{profile.name || "Operator"}</strong>
                  <small>{profile.email}</small>
                </span>
                <ChevronDown size={15} className={profileOpen ? "flip" : ""} />
              </button>

              {profileOpen && (
                <div className="profile-menu">
                  <div className="profile-menu-head">
                    <strong>{profile.name || "Operator"}</strong>
                    <small>{profile.email}</small>
                  </div>
                  <button onClick={() => navigate("My Profile")}>
                    <User size={16} /> My profile
                  </button>
                  <button onClick={() => navigate("Settings")}>
                    <Settings size={16} /> Settings
                  </button>
                  <div className="menu-divider" />
                  <button
                    className="menu-danger"
                    onClick={() => {
                      setProfileOpen(false);
                      setLogoutOpen(true);
                    }}
                  >
                    <LogOut size={16} /> Sign out
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        <main className="content" key={page}>{currentPage}</main>

        <footer className="page-footer">
          <span>IdentityGuard AI · AI-based fake identity and document screening</span>
          <span>Human review support · not an authenticity verdict</span>
        </footer>
      </div>

      {logoutOpen && (
        <Modal
          title="Sign out?"
          description="Selected files and on-screen results will be cleared. Saved screenings remain in the database."
          onClose={() => setLogoutOpen(false)}
        >
          <div className="modal-actions">
            <button className="btn btn-secondary" onClick={() => setLogoutOpen(false)} disabled={loggingOut}>
              Stay signed in
            </button>
            <button className="btn btn-primary" onClick={handleLogout} disabled={loggingOut}>
              {loggingOut ? <Spinner label="Signing out" /> : <><LogOut size={16} /> Sign out</>}
            </button>
          </div>
        </Modal>
      )}

      {deleteTarget && (
        <Modal
          title="Delete screening?"
          description={`Record #${deleteTarget.id}${deleteTarget.file_name ? ` (${deleteTarget.file_name})` : ""} and its stored module results will be permanently removed.`}
          onClose={() => setDeleteTarget(null)}
        >
          <div className="modal-actions">
            <button className="btn btn-secondary" onClick={() => setDeleteTarget(null)} disabled={deleting}>
              Cancel
            </button>
            <button className="btn btn-danger" onClick={confirmDelete} disabled={deleting}>
              {deleting ? <Spinner label="Deleting" /> : <><Trash2 size={16} /> Delete</>}
            </button>
          </div>
        </Modal>
      )}

      {notice && (
        <div className={`toast toast-${notice.tone}`} role="status">
          {notice.tone === "danger" || notice.tone === "warning" ? (
            <AlertTriangle size={17} />
          ) : notice.tone === "success" ? (
            <CheckCircle2 size={17} />
          ) : (
            <Info size={17} />
          )}
          <p>{notice.text}</p>
          <button className="icon-btn" aria-label="Dismiss" onClick={() => setNotice(null)}>
            <X size={15} />
          </button>
        </div>
      )}
    </div>
  );
}

export default App;
