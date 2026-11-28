import { useState, useEffect, useRef ,useMemo } from "react";
import {
  ShieldCheck, LayoutDashboard, FileSearch, ScanFace,
  ShieldAlert, History, Settings, UploadCloud, FileText,
  CheckCircle2, AlertTriangle, Bell, Activity, ChevronRight,
  Menu, X, Fingerprint, ScanLine, Cpu, Lock, Zap, Globe,
  ArrowUpRight, Search, LogOut, Eye, EyeOff, Mail,
  User, Database, Layers, RefreshCw, Camera, Plus,
  Terminal, ChevronDown
} from "lucide-react";

import "./App.css";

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
  getScreening
} from "./authApi";

const navigation = [
  { name: "Dashboard", icon: LayoutDashboard },
  { name: "Document Screening", icon: FileSearch },
  { name: "OCR Extraction", icon: ScanLine },
  { name: "Face Verification", icon: ScanFace },
  { name: "Risk Assessment", icon: ShieldAlert },
  { name: "Screening History", icon: History },
  { name: "My Profile", icon: User },
  { name: "Settings", icon: Settings }
];

const stats = [
  { title: "Total Screenings", icon: Layers, color: "purple" },
  { title: "Verified Identities", icon: ShieldCheck, color: "green" },
  { title: "Flagged Documents", icon: AlertTriangle, color: "orange" },
  { title: "High Risk Cases", icon: ShieldAlert, color: "red" }
];

const emptyProfile = {
  name: "",
  email: "",
  phone: "",
  organization: "",
  joined: ""
};

function formatUser(user) {
  return {
    name: user.full_name || "",
    email: user.email || "",
    phone: user.phone || "",
    organization: user.organization || "",
    joined: user.created_at
      ? new Date(user.created_at).toLocaleDateString()
      : ""
  };
}

const ASSESSMENT_LABELS = {
  no_significant_anomalies: "No significant anomalies",
  potential_anomalies: "Potential anomalies - review suggested",
  analysis_inconclusive: "Inconclusive"
};

function assessmentLabel(value) {
  return ASSESSMENT_LABELS[value] || "Not available";
}

function assessmentTag(value) {
  return value === "no_significant_anomalies" ? "teal" : "amber";
}

function formatDate(value) {
  if (!value) return "--";

  const date = new Date(value);

  return Number.isNaN(date.getTime()) ? "--" : date.toLocaleString();
}

function prettyLabel(key) {
  return String(key)
    .replace(/_/g, " ")
    .replace(/\b\w/g, letter => letter.toUpperCase());
}

/* RADAR */

function Radar() {
  return (
    <div className="radar">
      <div className="radar-ring ring-one" />
      <div className="radar-ring ring-two" />
      <div className="radar-ring ring-three" />
      <div className="radar-cross horizontal" />
      <div className="radar-cross vertical" />
      <div className="radar-sweep" />

      <div className="radar-core">
        <ShieldCheck size={66} strokeWidth={1.3} />
      </div>

      <span className="radar-dot dot-one" />
      <span className="radar-dot dot-two" />
      <span className="radar-dot dot-three" />
    </div>
  );
}

/* PANEL */

function Panel({ title, subtitle, icon: Icon, children }) {
  return (
    <section className="panel">
      <div className="panel-header">
        <div>
          <h2>{title}</h2>
          <p>{subtitle}</p>
        </div>

        {Icon && (
          <div className="panel-icon">
            <Icon size={21} />
          </div>
        )}
      </div>

      {children}
    </section>
  );
}

/* FILE UPLOAD */

function UploadBox({ label, imageOnly = false, file, onFile }) {
  const input = useRef(null);

  const preview = useMemo(() => {
    if (!file || !file.type.startsWith("image/")) {
      return "";
    }

    return URL.createObjectURL(file);
  }, [file]);

  useEffect(() => {
    if (!preview) return;

    return () => URL.revokeObjectURL(preview);
  }, [preview]);

  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  function selectFile(selected) {
    if (!selected) return;

    const allowed = imageOnly
      ? ["image/jpeg", "image/png"]
      : ["image/jpeg", "image/png", "application/pdf"];

    if (!allowed.includes(selected.type)) {
      setError("Unsupported file format.");
      return;
    }

    if (selected.size > 10 * 1024 * 1024) {
      setError("Maximum file size is 10 MB.");
      return;
    }

    setError("");
    onFile(selected);
  }

  return (
    <div>
      <div
        className={`upload-zone ${dragging ? "dragging" : ""}`}
        onDragOver={e => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={e => {
          e.preventDefault();
          setDragging(false);
          selectFile(e.dataTransfer.files[0]);
        }}
      >
        <input
          ref={input}
          type="file"
          hidden
          accept={imageOnly ? ".jpg,.jpeg,.png" : ".jpg,.jpeg,.png,.pdf"}
          onChange={e => {
            selectFile(e.target.files[0]);
            e.target.value = "";
          }}
        />

        {preview ? (
          <div className="image-preview">
            <img src={preview} alt="Selected file" />
            <div className="preview-corner top-left" />
            <div className="preview-corner top-right" />
            <div className="preview-corner bottom-left" />
            <div className="preview-corner bottom-right" />
          </div>
        ) : (
          <div className="upload-symbol">
            {imageOnly
              ? <Camera size={34} />
              : <UploadCloud size={34} />}
          </div>
        )}

        <h3>{file ? file.name : label}</h3>

        <p>
          {file
            ? `${(file.size / 1024).toFixed(1)} KB`
            : "Drag and drop your file here"}
        </p>

        <button
          type="button"
          className="secondary-btn"
          onClick={() => input.current.click()}
        >
          {file ? "Change File" : "Browse Files"}
        </button>

        <small>
          {imageOnly ? "JPG, PNG" : "JPG, PNG, PDF"}
          {" · Maximum 10 MB"}
        </small>
      </div>

      {file && (
        <button
          className="text-btn danger-text"
          onClick={() => {
            onFile(null);
            setError("");
          }}
        >
          <X size={15} /> Remove file
        </button>
      )}

      {error && <p className="error-text">{error}</p>}
    </div>
  );
}

/* LIVE CAMERA */

function LiveCamera({ onCapture, onClose }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const canvasRef = useRef(null);
  const activeRef = useRef(false);

  const [ready, setReady] = useState(false);
  const [error, setError] = useState("");
  const [capturing, setCapturing] = useState(false);

  useEffect(() => {
    let active = true;
    activeRef.current = true;

    async function startCamera() {
      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error("Camera requires localhost or HTTPS.");
        }

        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: "user",
            width: { ideal: 1280 },
            height: { ideal: 720 }
          },
          audio: false
        });

        if (!active) {
          stream.getTracks().forEach(track => track.stop());
          return;
        }

        streamRef.current = stream;

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      } catch (err) {
        if (!active) return;

        if (err.name === "NotAllowedError") {
          setError("Camera permission denied.");
        } else if (err.name === "NotFoundError") {
          setError("No camera detected.");
        } else {
          setError("Unable to open camera. Check browser permissions.");
        }
      }
    }

    startCamera();

    return () => {
      active = false;
      activeRef.current = false;
      streamRef.current?.getTracks().forEach(track => track.stop());
    };
  }, []);

  function capturePhoto() {
    const video = videoRef.current;
    const canvas = canvasRef.current;

    if (!video || !video.videoWidth || capturing) return;

    setCapturing(true);

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(blob => {
      if (!activeRef.current) return;

      if (!blob) {
        setCapturing(false);
        setError("Could not capture image.");
        return;
      }

      const file = new File(
        [blob],
        `selfie-${Date.now()}.jpg`,
        { type: "image/jpeg" }
      );

      onCapture(file);
    }, "image/jpeg", 0.9);
  }

  return (
    <div className="modal-backdrop">
      <div
        className="camera-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Live face capture"
      >
        <div className="camera-header">
          <div>
            <h2>Live Face Capture</h2>
            <p>Biometric verification workspace</p>
          </div>

          <button
            className="icon-btn"
            onClick={onClose}
            aria-label="Close camera"
          >
            <X size={24} />
          </button>
        </div>

        {error ? (
          <div className="camera-error">
            <AlertTriangle size={42} />
            <p>{error}</p>
          </div>
        ) : (
          <div className="camera-view">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              onCanPlay={() => setReady(true)}
            />

            <div className="camera-live">
              <span className="live-dot" />
              {ready ? "LIVE CAMERA" : "CONNECTING"}
            </div>

            <div className="face-guide" />
            <div className="camera-scan-line" />

            <div className="camera-instruction">
              Position your face inside the frame
            </div>
          </div>
        )}

        <canvas ref={canvasRef} hidden />

        <div className="camera-actions">
          <button className="secondary-btn" onClick={onClose}>
            Cancel
          </button>

          <button
            className="primary-btn"
            disabled={!ready || !!error || capturing}
            onClick={capturePhoto}
          >
            <Camera size={20} />
            {capturing ? "Capturing..." : "Capture Selfie"}
          </button>
        </div>

        <p className="camera-privacy">
          <Lock size={14} />
          Your image stays in the local workspace.
        </p>
      </div>
    </div>
  );
}

/* RISK GAUGE */

function RiskGauge({ caption = "Awaiting AI analysis" }) {
  return (
    <div className="risk-gauge">
      <svg viewBox="0 0 240 150">
        <path
          d="M25 120 A95 95 0 0 1 215 120"
          fill="none"
          stroke="#1c2940"
          strokeWidth="16"
          strokeLinecap="round"
        />

        <path
          d="M25 120 A95 95 0 0 1 72 38"
          fill="none"
          stroke="#2dd4bf"
          strokeWidth="12"
          strokeLinecap="round"
        />

        <path
          d="M82 33 A95 95 0 0 1 158 33"
          fill="none"
          stroke="#fbbf24"
          strokeWidth="12"
          strokeLinecap="round"
        />

        <path
          d="M168 38 A95 95 0 0 1 215 120"
          fill="none"
          stroke="#fb7185"
          strokeWidth="12"
          strokeLinecap="round"
        />

        <text
          x="120"
          y="100"
          textAnchor="middle"
          fill="#eef2ff"
          fontSize="36"
          fontWeight="700"
        >
          --
        </text>

        <text
          x="120"
          y="122"
          textAnchor="middle"
          fill="#8493ad"
          fontSize="11"
          letterSpacing="2"
        >
          RISK SCORE
        </text>
      </svg>

      <div className="risk-legend">
        <span><i className="green-dot" /> Low</span>
        <span><i className="orange-dot" /> Medium</span>
        <span><i className="red-dot" /> High</span>
      </div>

      <p className="muted centered">{caption}</p>
    </div>
  );
}

/* LOGIN AND REGISTRATION */

function Login({ onLogin, message }) {
  const [isRegister, setIsRegister] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(message || "");
  const [success, setSuccess] = useState("");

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
        await registerUser(
          fullName.trim(),
          email.trim(),
          password
        );

        setSuccess("Account created successfully. Please sign in.");
        setIsRegister(false);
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

  function switchMode() {
    setIsRegister(previous => !previous);
    setError("");
    setSuccess("");
    setPassword("");
    setConfirmPassword("");
    setShowPassword(false);
  }

  return (
    <div className="login-layout">

      <div className="login-visual">
        <div className="login-brand">
          <ShieldCheck size={32} />
          IdentityGuard<span>AI</span>
        </div>

        <Radar />

        <h1>
          Trust is earned.<br />
          <span>Identity is verified.</span>
        </h1>

        <p>
          Intelligent identity screening powered by document
          analysis, biometric verification and fraud intelligence.
        </p>

        <div className="login-features">
          <span><Fingerprint size={18} /> Biometrics</span>
          <span><Cpu size={18} /> AI Analysis</span>
          <span><ShieldCheck size={18} /> Verification</span>
        </div>
      </div>

      <div className="login-form-side">
        <form className="login-form" onSubmit={handleSubmit}>

          <div className="upload-symbol">
            {isRegister
              ? <User size={30} />
              : <Lock size={30} />}
          </div>

          <div className="eyebrow">OPERATOR WORKSPACE</div>

          <h2>
            {isRegister ? "Create account." : "Welcome back."}
          </h2>

          <p>
            {isRegister
              ? "Register to access your identity screening workspace."
              : "Sign in to your identity intelligence workspace."}
          </p>

          {error && (
            <div className="auth-error" role="alert">
              <AlertTriangle size={18} />
              <span>{error}</span>
            </div>
          )}

          {success && (
            <div className="auth-success" role="status">
              <CheckCircle2 size={18} />
              <span>{success}</span>
            </div>
          )}

          {isRegister && (
            <>
              <label htmlFor="register-name">Full name</label>

              <div className="input-wrap">
                <User size={18} />

                <input
                  id="register-name"
                  placeholder="Enter your full name"
                  value={fullName}
                  onChange={e => setFullName(e.target.value)}
                  maxLength={100}
                  autoComplete="name"
                  required
                />
              </div>
            </>
          )}

          <label htmlFor="login-email">Email address</label>

          <div className="input-wrap">
            <Mail size={18} />

            <input
              id="login-email"
              type="email"
              placeholder="operator@example.com"
              value={email}
              onChange={e => setEmail(e.target.value)}
              autoComplete="email"
              required
            />
          </div>

          <label htmlFor="login-password">Password</label>

          <div className="input-wrap">
            <Lock size={18} />

            <input
              id="login-password"
              type={showPassword ? "text" : "password"}
              placeholder={
                isRegister
                  ? "Minimum 8 characters"
                  : "Enter your password"
              }
              value={password}
              onChange={e => setPassword(e.target.value)}
              minLength={isRegister ? 8 : 1}
              maxLength={128}
              autoComplete={
                isRegister ? "new-password" : "current-password"
              }
              required
            />

            <button
              type="button"
              className="icon-btn"
              aria-label="Toggle password visibility"
              onClick={() => setShowPassword(!showPassword)}
            >
              {showPassword
                ? <EyeOff size={18} />
                : <Eye size={18} />}
            </button>
          </div>

          {isRegister && (
            <>
              <label htmlFor="confirm-password">
                Confirm password
              </label>

              <div className="input-wrap">
                <Lock size={18} />

                <input
                  id="confirm-password"
                  type={showPassword ? "text" : "password"}
                  placeholder="Re-enter your password"
                  value={confirmPassword}
                  onChange={e => setConfirmPassword(e.target.value)}
                  autoComplete="new-password"
                  maxLength={128}
                  required
                />
              </div>
            </>
          )}

          <button
            className="primary-btn full-width"
            type="submit"
            disabled={loading}
          >
            {loading
              ? "Please wait..."
              : isRegister
                ? "Create Account"
                : "Enter Workspace"}

            {!loading && <ArrowUpRight size={18} />}
          </button>

          <button
            type="button"
            className="secondary-btn full-width"
            onClick={switchMode}
            disabled={loading}
          >
            {isRegister
              ? "Already registered? Sign In"
              : "New user? Create Account"}
          </button>

          <p className="demo-notice">
            <Lock size={12} /> IdentityGuard AI Authentication
          </p>

        </form>
      </div>
    </div>
  );
}

/* MAIN APPLICATION */

function App() {
  const [loggedIn, setLoggedIn] = useState(false);
  const [authLoading, setAuthLoading] = useState(true);
  const [authMessage, setAuthMessage] = useState("");
  const [profileSaving, setProfileSaving] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);

  const [username, setUsername] = useState("");
  const [page, setPage] = useState("Dashboard");

  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [logoutOpen, setLogoutOpen] = useState(false);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [notifications, setNotifications] = useState(false);

  const [profile, setProfile] = useState(emptyProfile);
  const [profileDraft, setProfileDraft] = useState(emptyProfile);

  const [documentFile, setDocumentFile] = useState(null);
  const [identityPhoto, setIdentityPhoto] = useState(null);
  const [selfie, setSelfie] = useState(null);

  const [scanning, setScanning] = useState(false);
  const [notice, setNotice] = useState("");
  const [screeningResult, setScreeningResult] = useState(null);
  const [screeningStats, setScreeningStats] = useState(null);

  const [apiUrl, setApiUrl] = useState("http://127.0.0.1:8000");
  const [backendStatus, setBackendStatus] = useState("Not checked");
  const [animations, setAnimations] = useState(true);
  const [search, setSearch] = useState("");
  const [records, setRecords] = useState([]);

  const profileMenuRef = useRef(null);

  /* RESTORE SESSION */

  useEffect(() => {
    let active = true;

    async function restoreSession() {
      if (!getToken()) {
        if (active) setAuthLoading(false);
        return;
      }

      try {
        const user = await getCurrentUser();

        if (active) {
          handleLogin(user);
        }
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

    restoreSession();

    return () => {
      active = false;
    };
  }, []);

  /* SESSION VALIDATION */

  useEffect(() => {
    if (!loggedIn) return;

    let active = true;

    async function validateSession() {
      try {
        await getCurrentUser();
      } catch (err) {
        if (active && err.status === 401) {
          clearWorkspace();
          setAuthMessage("Session expired. Please sign in again.");
        }
      }
    }

    const timer = setInterval(validateSession, 30000);

    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [loggedIn]);

  /* LOAD SAVED SCREENINGS */

  useEffect(() => {
    if (!loggedIn) return;

    let active = true;

    async function loadSavedScreenings() {
      try {
        const [history, summary] = await Promise.all([
          getScreeningHistory(),
          getScreeningStats()
        ]);

        if (active && getToken()) {
          setRecords(history);
          setScreeningStats(summary);
        }
      } catch (err) {
        if (!active) return;

        if (err.status === 401) {
          clearWorkspace();
          setAuthMessage("Session expired. Please sign in again.");
        } else {
          setNotice(err.message);
        }
      }
    }

    loadSavedScreenings();

    return () => {
      active = false;
    };
  }, [loggedIn]);

  useEffect(() => {
    if (!notice) return;

    const timer = setTimeout(() => setNotice(""), 6000);

    return () => clearTimeout(timer);
  }, [notice]);

  useEffect(() => {
    function closeMenu(event) {
      if (
        profileMenuRef.current &&
        !profileMenuRef.current.contains(event.target)
      ) {
        setProfileOpen(false);
      }
    }

    document.addEventListener("mousedown", closeMenu);

    return () => {
      document.removeEventListener("mousedown", closeMenu);
    };
  }, []);

  useEffect(() => {
    function handleEscape(event) {
      if (event.key === "Escape") {
        setCameraOpen(false);
        setLogoutOpen(false);
        setProfileOpen(false);
        setNotifications(false);
      }
    }

    document.addEventListener("keydown", handleEscape);

    return () => {
      document.removeEventListener("keydown", handleEscape);
    };
  }, []);

  /* AUTHENTICATION HANDLERS */

  function handleLogin(user) {
    const account = formatUser(user);

    setUsername(account.name);
    setProfile(account);
    setProfileDraft({ ...account });
    setLoggedIn(true);
    setAuthMessage("");
    setBackendStatus("Connected");
    setPage("Dashboard");
  }

  function clearWorkspace() {
    removeToken();

    setLoggedIn(false);
    setLogoutOpen(false);
    setProfileOpen(false);
    setCameraOpen(false);
    setSidebarOpen(false);
    setNotifications(false);

    setDocumentFile(null);
    setIdentityPhoto(null);
    setSelfie(null);

    setRecords([]);
    setScreeningStats(null);
    setScreeningResult(null);
    setScanning(false);
    setNotice("");

    setUsername("");
    setProfile({ ...emptyProfile });
    setProfileDraft({ ...emptyProfile });

    setSearch("");
    setPage("Dashboard");
  }

  async function handleLogout() {
    if (loggingOut || profileSaving) return;

    setLoggingOut(true);

    let message = "";

    try {
      await logoutUser();
    } catch (err) {
      if (err.status !== 401) {
        message =
          "Signed out locally, but server logout could not be confirmed.";
      }
    } finally {
      clearWorkspace();
      setAuthMessage(message);
      setLoggingOut(false);
    }
  }

  async function saveProfile(event) {
    event.preventDefault();

    if (profileSaving || loggingOut) return;

    if (!profileDraft.name.trim()) {
      setNotice("Please enter your full name.");
      return;
    }

    setProfileSaving(true);

    try {
      const result = await updateProfile({
        ...profileDraft,
        name: profileDraft.name.trim()
      });

      const updated = formatUser(result.user);

      setProfile(updated);
      setProfileDraft({ ...updated });
      setUsername(updated.name);

      setNotice("Profile updated successfully.");
    } catch (err) {
      if (err.status === 401) {
        clearWorkspace();
        setAuthMessage("Session expired. Please sign in again.");
      } else {
        setNotice(err.message);
      }
    } finally {
      setProfileSaving(false);
    }
  }

  /* BACKEND CONNECTION */

  async function checkBackend() {
    setBackendStatus("Checking...");

    try {
      const response = await fetch(
        `${apiUrl.replace(/\/$/, "")}/health`
      );

      const data = await response.json();

      setBackendStatus(
        response.ok && data.status === "healthy"
          ? "Connected"
          : "Unavailable"
      );
    } catch {
      setBackendStatus("Disconnected");
    }
  }

  function navigate(nextPage) {
    setPage(nextPage);
    setSidebarOpen(false);
    setProfileOpen(false);

    if (nextPage === "My Profile") {
      setProfileDraft({ ...profile });
    }

    window.scrollTo({ top: 0, behavior: "auto" });
  }

  /* SCREENING API */

  function handleApiError(err) {
    if (err.status === 401) {
      clearWorkspace();
      setAuthMessage("Session expired. Please sign in again.");
    } else {
      setNotice(err.message);
    }
  }

  async function refreshData() {
    try {
      const [history, summary] = await Promise.all([
        getScreeningHistory(),
        getScreeningStats()
      ]);

      if (!getToken()) return;

      setRecords(history);
      setScreeningStats(summary);
    } catch (err) {
      handleApiError(err);
    }
  }

  async function runScreening() {
    if (scanning || !documentFile) return;

    setScanning(true);

    try {
      const result = await createScreening(
        documentFile,
        "Identity Document"
      );

      if (!getToken()) return;

      setScreeningResult(result);

      setNotice(
        result.status === "Completed"
          ? "Screening completed and saved."
          : "Screening finished with errors. See the remarks."
      );
    } catch (err) {
      handleApiError(err);
    } finally {
      setScanning(false);
    }

    if (getToken()) {
      await refreshData();
    }
  }

  async function openRecord(record) {
    try {
      const detail = await getScreening(record.id);

      if (!getToken()) return;

      setScreeningResult(detail);
      navigate("Document Screening");
    } catch (err) {
      handleApiError(err);
    }
  }

  function statValue(title) {
    if (!screeningStats) return "--";

    if (title === "Total Screenings") return screeningStats.total;
    if (title === "Flagged Documents") return screeningStats.potential_anomalies;

    return "--";
  }

  function statNote(title) {
    if (title === "Total Screenings") {
      return screeningStats
        ? `${screeningStats.completed} completed, ${screeningStats.failed} failed`
        : "No data loaded";
    }

    if (title === "Flagged Documents") {
      return "Potential anomalies for review";
    }

    if (title === "Verified Identities") {
      return "Needs decision engine (not implemented)";
    }

    return "Needs risk scoring (not implemented)";
  }

  /* VERIFICATION PIPELINE */

  function renderPipeline() {
    const steps = [
      { title: "Document Upload", icon: UploadCloud },
      { title: "OCR Extraction", icon: ScanLine },
      { title: "Fraud Analysis", icon: Cpu },
      { title: "Risk Report", icon: ShieldCheck }
    ];

    function stepState(index) {
      if (index === 0) {
        return {
          active: true,
          text: screeningResult
            ? "Uploaded"
            : documentFile
              ? "File selected"
              : "Awaiting input"
        };
      }

      if (index === 1) {
        return screeningResult?.ocr
          ? { active: true, text: "Completed" }
          : { active: false, text: "Awaiting input" };
      }

      if (index === 2) {
        return screeningResult?.tampering
          ? { active: true, text: "Completed" }
          : { active: false, text: "Awaiting input" };
      }

      return { active: false, text: "Not implemented" };
    }

    return (
      <div className="pipeline">
        {steps.map((step, index) => {
          const Icon = step.icon;
          const state = stepState(index);

          return (
            <div className="pipeline-step" key={step.title}>
              <div className={`step-icon ${state.active ? "step-active" : ""}`}>
                <Icon size={22} />
              </div>

              <span className="step-number">0{index + 1}</span>

              <strong>{step.title}</strong>

              <small>{state.text}</small>
            </div>
          );
        })}
      </div>
    );
  }

  /* SCREENING HISTORY */

  function renderHistory() {
    const filtered = records.filter(record =>
      `${record.file_name || ""} ${record.document_type || ""} ${record.status}`
        .toLowerCase()
        .includes(search.toLowerCase())
    );

    return (
      <Panel
        title="Screening History"
        subtitle="Your saved screening records"
        icon={History}
      >
        <div className="input-wrap search-input">
          <Search size={18} />

          <input
            placeholder="Search records..."
            value={search}
            onChange={e => setSearch(e.target.value)}
          />
        </div>

        <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Document / Identity</th>
                <th>Module</th>
                <th>Date</th>
                <th>Risk Score</th>
                <th>Status</th>
              </tr>
            </thead>

            <tbody>
              {filtered.map(record => (
                <tr
                  key={record.id}
                  tabIndex={0}
                  title="View saved results"
                  style={{ cursor: "pointer" }}
                  onClick={() => openRecord(record)}
                  onKeyDown={e => {
                    if (e.key === "Enter") openRecord(record);
                  }}
                >
                  <td>{record.file_name || "Document"}</td>
                  <td>{record.document_type || "Document"}</td>
                  <td>{formatDate(record.created_at)}</td>
                  <td>{record.risk_score ?? "--"}</td>
                  <td>
                    <span
                      className={`tag ${
                        record.status === "Completed" ? "teal" : "amber"
                      }`}
                    >
                      {record.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {filtered.length === 0 && (
            <div className="empty-state">
              <Database size={38} />
              <h3>No screening records found</h3>
              <p>Your saved screenings will appear here.</p>
            </div>
          )}
        </div>
      </Panel>
    );
  }

  /* DASHBOARD */

  function renderDashboard() {
    return (
      <>
        <div className="hero">
          <div className="hero-content">

            <div className="hero-tag">
              <span className="live-dot" />
              AI IDENTITY INTELLIGENCE
            </div>

            <h1>
              Intelligent screening.<br />
              <span>Smarter security.</span>
            </h1>

            <p>
              Welcome, {username}. Detect fake identities,
              analyze documents and uncover potential fraud
              with AI-powered verification.
            </p>

            <button
              className="primary-btn"
              onClick={() => navigate("Document Screening")}
            >
              <Plus size={19} />
              New Screening
              <ArrowUpRight size={17} />
            </button>
          </div>

          <div className="hero-visual">
            <Radar />
          </div>
        </div>

        <div className="stats-grid">
          {stats.map(stat => {
            const Icon = stat.icon;

            return (
              <div
                className={`stat-card ${stat.color}`}
                key={stat.title}
              >
                <div className="stat-top">
                  <span>{stat.title}</span>

                  <div className="stat-icon">
                    <Icon size={22} />
                  </div>
                </div>

                <h2>{statValue(stat.title)}</h2>

                <div className="stat-bottom">
                  <span>{statNote(stat.title)}</span>
                  <ArrowUpRight size={15} />
                </div>
              </div>
            );
          })}
        </div>

        <div className="dashboard-grid">
          <Panel
            title="Document Intelligence"
            subtitle="Start a new identity screening"
            icon={FileSearch}
          >
            <UploadBox
              label="Upload identity document"
              imageOnly
              file={documentFile}
              onFile={setDocumentFile}
            />

            <button
              className="primary-btn full-width"
              disabled={!documentFile || scanning}
              onClick={() => navigate("Document Screening")}
            >
              <Zap size={18} />
              Continue to Screening
            </button>
          </Panel>

          <Panel
            title="Risk Intelligence"
            subtitle="Identity threat assessment"
            icon={ShieldAlert}
          >
            <RiskGauge caption="Risk scoring not implemented yet" />

            <button
              className="secondary-btn full-width"
              onClick={() => navigate("Risk Assessment")}
            >
              View Risk Analysis
              <ChevronRight size={17} />
            </button>
          </Panel>
        </div>

        <Panel
          title="Verification Pipeline"
          subtitle="AI-powered screening workflow"
          icon={Layers}
        >
          {renderPipeline()}
        </Panel>

        <div className="two-column">
          <Panel
            title="System Status"
            subtitle="Application connectivity"
            icon={Activity}
          >
            <div className="status-row">
              <span>Frontend Application</span>
              <span className="tag teal">Online</span>
            </div>

            <div className="status-row">
              <span>Backend API</span>
              <span className={`tag ${backendStatus === "Connected" ? "teal" : "amber"}`}>
                {backendStatus}
              </span>
            </div>

            <div className="status-row">
              <span>Authentication</span>
              <span className="tag teal">Active</span>
            </div>

            {[
              ["OCR Engine", true],
              ["Tampering Analysis", true],
              ["Face Recognition", false],
              ["Risk Scoring", false]
            ].map(([name, implemented]) => {
              const available =
                implemented && backendStatus === "Connected";

              return (
                <div className="status-row" key={name}>
                  <span>{name}</span>
                  <span className={`tag ${available ? "teal" : "amber"}`}>
                    {!implemented
                      ? "Not implemented"
                      : available
                        ? "Available"
                        : "Unknown"}
                  </span>
                </div>
              );
            })}

            <button
              className="secondary-btn full-width"
              onClick={checkBackend}
            >
              <RefreshCw size={16} />
              Check Connection
            </button>
          </Panel>

          <Panel
            title="Security Activity"
            subtitle="Workspace events"
            icon={Terminal}
          >
            <div className="terminal-box">
              <p><span>✓</span> Frontend initialized</p>
              <p><span>✓</span> Authentication successful</p>
              <p><span>✓</span> User profile loaded</p>
              <p><span>✓</span> Database-backed account active</p>
              <p><span>✓</span> Screening API connected</p>
              <p><span>✓</span> Camera interface ready</p>

              <p className="terminal-pending">
                › Face matching and risk scoring not yet implemented
              </p>

              <p className="terminal-cursor">_</p>
            </div>
          </Panel>
        </div>

        {renderHistory()}
      </>
    );
  }

  /* DOCUMENT SCREENING */

  function renderDocument() {
    const result = screeningResult;

    const modules = [
      [
        "OCR Text Extraction",
        "Extract document information",
        result?.ocr
          ? ["Completed", "teal"]
          : ["Pending", "amber"]
      ],
      [
        "Tampering Detection",
        "Identify possible modifications",
        result?.tampering
          ? [
              assessmentLabel(result.tampering.assessment),
              assessmentTag(result.tampering.assessment)
            ]
          : ["Pending", "amber"]
      ],
      [
        "Document Authenticity",
        "Evaluate document characteristics",
        ["Not available", "amber"]
      ],
      [
        "Risk Intelligence",
        "Assess potential fraud indicators",
        ["Not implemented", "amber"]
      ]
    ];

    return (
      <div className="two-column">
        <Panel
          title="Upload Identity Document"
          subtitle="Select a document for screening"
          icon={FileSearch}
        >
          <UploadBox
            label="Drop your identity document"
            imageOnly
            file={documentFile}
            onFile={setDocumentFile}
          />

          <button
            className="primary-btn full-width"
            disabled={!documentFile || scanning}
            onClick={runScreening}
          >
            <ScanLine size={19} />
            {scanning ? "Screening..." : "Start Screening"}
          </button>
        </Panel>

        <Panel
          title="AI Analysis Engine"
          subtitle="Document verification modules"
          icon={Cpu}
        >
          {modules.map(([title, text, [label, color]]) => (
            <div className="module-row" key={title}>
              <div className="module-icon">
                <Cpu size={19} />
              </div>

              <div>
                <strong>{title}</strong>
                <p>{text}</p>
              </div>

              <span className={`tag ${color}`}>{label}</span>
            </div>
          ))}

          {result ? (
            <>
              <div className="info-box">
                <Activity size={20} />
                {result.file_name} - {result.status}
                {result.remarks ? `: ${result.remarks}` : ""}
              </div>

              {result.tampering && (
                <div className="info-box">
                  <AlertTriangle size={20} />
                  {result.notices.tampering}
                </div>
              )}

              {result.ocr && (
                <div className="info-box">
                  <Cpu size={20} />
                  {result.notices.ocr}
                </div>
              )}

              <div className="info-box">
                <Lock size={20} />
                {result.notices.risk}
              </div>
            </>
          ) : (
            <div className="info-box">
              <Activity size={20} />
              Upload a document and start screening to see results
              from the backend.
            </div>
          )}
        </Panel>
      </div>
    );
  }

  /* OCR EXTRACTION */

  function renderOCR() {
    const ocr = screeningResult?.ocr;
    const parsed = ocr?.extracted_fields;
    const fields = parsed?.fields ? Object.values(parsed.fields) : [];
    const missing = parsed?.missing || [];

    const placeholderFields = [
      "Full Name",
      "Document Number",
      "Date of Birth",
      "Document Type",
      "Issue Date",
      "Expiry Date",
      "Address"
    ];

    return (
      <div className="two-column">
        <Panel
          title="Document Source"
          subtitle="Select an image for text extraction"
          icon={FileText}
        >
          <UploadBox
            label="Upload document for OCR"
            imageOnly
            file={documentFile}
            onFile={setDocumentFile}
          />

          <button
            className="primary-btn full-width"
            disabled={!documentFile || scanning}
            onClick={runScreening}
          >
            <ScanLine size={18} />
            {scanning ? "Extracting..." : "Extract Text"}
          </button>

          <div className="info-box">
            <Cpu size={20} />
            OCR runs as part of the full screening, and the result
            is saved to your history.
          </div>
        </Panel>

        <Panel
          title="Extracted Information"
          subtitle="Structured document data"
          icon={ScanLine}
        >
          {!ocr &&
            placeholderFields.map(field => (
              <div className="data-field" key={field}>
                <label>{field}</label>
                <div>Awaiting extraction</div>
              </div>
            ))}

          {ocr &&
            fields.map(field => (
              <div className="data-field" key={field.name}>
                <label>{prettyLabel(field.name)}</label>
                <div>{field.value}</div>
              </div>
            ))}

          {ocr &&
            missing.map(name => (
              <div className="data-field" key={`missing-${name}`}>
                <label>{prettyLabel(name)}</label>
                <div>Not found</div>
              </div>
            ))}

          {ocr && (
            <div className="data-field">
              <label>Raw OCR Text</label>
              <div style={{ whiteSpace: "pre-wrap" }}>
                {ocr.extracted_text || "No text detected"}
              </div>
            </div>
          )}

          {ocr && typeof ocr.confidence_score === "number" && (
            <div className="data-field">
              <label>Mean OCR Confidence</label>
              <div>{ocr.confidence_score.toFixed(1)} (Tesseract, 0-100)</div>
            </div>
          )}

          <div className="info-box">
            <Cpu size={20} />
            {ocr
              ? screeningResult.notices.ocr
              : "OCR data will appear here after a screening is run."}
          </div>
        </Panel>
      </div>
    );
  }

  /* FACE VERIFICATION */

  function renderFace() {
    return (
      <>
        <div className="feature-banner">
          <Fingerprint size={48} />

          <div>
            <h2>Biometric Identity Verification</h2>

            <p>
              Compare an identity photograph with an uploaded
              image or live camera capture.
            </p>
          </div>
        </div>

        <div className="two-column">
          <Panel
            title="Identity Photograph"
            subtitle="Upload the photograph from an identity document"
            icon={User}
          >
            <UploadBox
              label="Upload identity photograph"
              imageOnly
              file={identityPhoto}
              onFile={setIdentityPhoto}
            />

            {identityPhoto && (
              <div className="info-box">
                <CheckCircle2 size={18} />
                Identity photograph selected.
              </div>
            )}
          </Panel>

          <Panel
            title="Live / Reference Photograph"
            subtitle="Upload a selfie or capture one using your camera"
            icon={Camera}
          >
            <UploadBox
              label="Upload reference image"
              imageOnly
              file={selfie}
              onFile={setSelfie}
            />

            <div className="camera-divider">
              <span>OR CAPTURE LIVE</span>
            </div>

            <button
              className="primary-btn full-width"
              onClick={() => setCameraOpen(true)}
            >
              <Camera size={20} />
              {selfie ? "Retake Selfie" : "Open Live Camera"}
            </button>

            {selfie && (
              <div className="info-box">
                <CheckCircle2 size={18} />
                Reference photograph selected.
              </div>
            )}
          </Panel>
        </div>

        <Panel
          title="Biometric Analysis"
          subtitle="Face similarity and verification results"
          icon={ScanFace}
        >
          <div className="biometric-result">
            <div className="face-target">
              <ScanFace size={70} strokeWidth={1} />
            </div>

            <div>
              <h2>-- %</h2>
              <p>Face similarity score</p>
              <span className="tag amber">Not analyzed</span>
            </div>
          </div>

          <button
            className="primary-btn full-width"
            disabled
          >
            <ScanFace size={19} />
            Face Matching Not Yet Available
          </button>

          <div className="info-box">
            <Lock size={19} />
            Camera capture is available. Face matching and liveness
            detection are not implemented in the backend yet, so no
            similarity score is produced.
          </div>
        </Panel>
      </>
    );
  }

  /* RISK ASSESSMENT */

  function renderRisk() {
    return (
      <>
        <div className="feature-banner">
          <ShieldAlert size={48} />

          <div>
            <h2>Fraud & Risk Intelligence</h2>
            <p>
              Review potential identity inconsistencies and
              document anomalies.
            </p>
          </div>
        </div>

        <div className="two-column">
          <Panel
            title="Overall Risk Score"
            subtitle="Combined screening assessment"
            icon={Activity}
          >
            <RiskGauge caption="Risk scoring not implemented yet" />
          </Panel>

          <Panel
            title="Risk Indicators"
            subtitle="Individual analysis components"
            icon={ShieldAlert}
          >
            {[
              ["Document Authenticity", "Not available"],
              ["Text Consistency", "Not available"],
              [
                "Image Manipulation",
                screeningResult?.tampering
                  ? assessmentLabel(screeningResult.tampering.assessment)
                  : "Pending"
              ],
              ["Face Similarity", "Not implemented"],
              ["Identity Consistency", "Not implemented"]
            ].map(([name, status]) => (
              <div className="risk-indicator" key={name}>
                <div>
                  <span>{name}</span>
                  <small>{status}</small>
                </div>

                <div className="progress-track">
                  <div style={{ width: "0%" }} />
                </div>
              </div>
            ))}
          </Panel>
        </div>

        <Panel
          title="Fraud Analysis Report"
          subtitle="Detailed screening findings"
          icon={FileSearch}
        >
          <div className="empty-state">
            <ShieldAlert size={44} />
            <h3>No risk assessment available</h3>
            <p>
              {screeningResult
                ? "Risk scoring is not implemented yet, so no risk assessment is produced. Tampering results are on the Document Screening page."
                : "Complete a screening to see findings."}
            </p>

            <button
              className="primary-btn"
              onClick={() => navigate("Document Screening")}
            >
              Go to Document Screening
            </button>
          </div>
        </Panel>
      </>
    );
  }

  /* DATABASE-CONNECTED PROFILE */

  function renderProfile() {
    return (
      <>
        <div className="profile-banner">
          <div className="profile-banner-grid" />

          <div className="large-avatar">
            {username.slice(0, 2).toUpperCase()}
          </div>

          <div className="profile-banner-info">
            <span className="tag purple-tag">
              WORKSPACE OPERATOR
            </span>

            <h1>{profile.name}</h1>
            <p>{profile.email}</p>

            <span className="profile-online">
              <span className="live-dot" />
              Active Session
            </span>
          </div>
        </div>

        <div className="two-column">
          <Panel
            title="Personal Information"
            subtitle="View and update your profile details"
            icon={User}
          >
            <form onSubmit={saveProfile}>

              <div className="profile-field">
                <label htmlFor="profile-name">Full Name</label>

                <div className="input-wrap">
                  <User size={18} />

                  <input
                    id="profile-name"
                    required
                    maxLength={100}
                    value={profileDraft.name}
                    placeholder="Enter your full name"
                    onChange={e => setProfileDraft({
                      ...profileDraft,
                      name: e.target.value
                    })}
                  />
                </div>
              </div>

              <div className="profile-field">
                <label htmlFor="profile-email">Email Address</label>

                <div className="input-wrap">
                  <Mail size={18} />

                  <input
                    id="profile-email"
                    type="email"
                    value={profileDraft.email}
                    readOnly
                  />
                </div>

                <small className="muted">
                  Registered email cannot be changed here.
                </small>
              </div>

              <div className="profile-field">
                <label htmlFor="profile-phone">Phone Number</label>

                <div className="input-wrap">
                  <User size={18} />

                  <input
                    id="profile-phone"
                    type="tel"
                    maxLength={20}
                    value={profileDraft.phone}
                    placeholder="Enter phone number"
                    onChange={e => setProfileDraft({
                      ...profileDraft,
                      phone: e.target.value
                    })}
                  />
                </div>
              </div>

              <div className="profile-field">
                <label htmlFor="profile-org">
                  Organization / University
                </label>

                <div className="input-wrap">
                  <Globe size={18} />

                  <input
                    id="profile-org"
                    maxLength={150}
                    value={profileDraft.organization}
                    placeholder="Enter organization"
                    onChange={e => setProfileDraft({
                      ...profileDraft,
                      organization: e.target.value
                    })}
                  />
                </div>
              </div>

              <div className="profile-field">
                <label>Workspace Role</label>

                <div className="input-wrap">
                  <ShieldCheck size={18} />
                  <input value="System Operator" readOnly />
                </div>
              </div>

              <button
                className="primary-btn full-width"
                type="submit"
                disabled={profileSaving || loggingOut}
              >
                <CheckCircle2 size={18} />

                {profileSaving ? "Saving..." : "Save Profile"}
              </button>

              <button
                type="button"
                className="secondary-btn full-width"
                disabled={profileSaving}
                onClick={() => setProfileDraft({ ...profile })}
              >
                Reset Changes
              </button>
            </form>
          </Panel>

          <div className="profile-side">
            <Panel
              title="Account Overview"
              subtitle="Your workspace information"
              icon={ShieldCheck}
            >
              <div className="status-row">
                <span>Account Type</span>
                <span className="tag purple-tag">Operator</span>
              </div>

              <div className="status-row">
                <span>Session Status</span>
                <span className="tag teal">Active</span>
              </div>

              <div className="status-row">
                <span>Member Since</span>
                <span>{profile.joined}</span>
              </div>

              <div className="status-row">
                <span>Authentication</span>
                <span className="tag teal">JWT</span>
              </div>

              <div className="status-row">
                <span>Profile Storage</span>
                <span className="tag teal">SQLite</span>
              </div>

              <div className="status-row">
                <span>Saved Screenings</span>
                <strong>
                  {screeningStats ? screeningStats.total : records.length}
                </strong>
              </div>
            </Panel>

            <Panel
              title="Account Security"
              subtitle="Manage your current session"
              icon={Lock}
            >
              <div className="info-box">
                <ShieldCheck size={22} />
                Your profile is stored in the backend database.
                Your account session uses JWT authentication.
              </div>

              <button
                className="logout-btn full-width"
                onClick={() => setLogoutOpen(true)}
              >
                <LogOut size={18} />
                Sign Out of Account
              </button>
            </Panel>
          </div>
        </div>
      </>
    );
  }

  /* SETTINGS */

  function renderSettings() {
    return (
      <div className="two-column">
        <Panel
          title="Workspace Preferences"
          subtitle="Customize your interface"
          icon={Settings}
        >
          <div className="status-row">
            <span>Interface Theme</span>
            <span className="tag purple-tag">Cybersecurity Dark</span>
          </div>

          <div className="status-row">
            <span>Interface Animations</span>

            <button
              className={`toggle ${animations ? "enabled" : ""}`}
              role="switch"
              aria-checked={animations}
              aria-label="Interface animations"
              onClick={() => setAnimations(!animations)}
            >
              <span />
            </button>
          </div>

          <div className="status-row">
            <span>Application Version</span>
            <span>3.0.0</span>
          </div>

          <div className="status-row">
            <span>Operator</span>
            <span>{username}</span>
          </div>

          <button
            className="secondary-btn full-width"
            onClick={() => navigate("My Profile")}
          >
            <User size={18} />
            Manage My Profile
          </button>

          <button
            className="secondary-btn full-width"
            onClick={() => {
              setDocumentFile(null);
              setIdentityPhoto(null);
              setSelfie(null);
              setScreeningResult(null);
              setNotice(
                "Selected files and on-screen results cleared. Saved screenings remain in your history."
              );
            }}
          >
            Clear Selected Files
          </button>
        </Panel>

        <Panel
          title="Backend Configuration"
          subtitle="FastAPI service connection"
          icon={Database}
        >
          <label className="field-label">
            Backend Health Check URL
          </label>

          <div className="input-wrap">
            <Globe size={18} />

            <input
              value={apiUrl}
              onChange={e => setApiUrl(e.target.value)}
            />
          </div>

          <div className="status-row">
            <span>Connection Status</span>

            <span className={`tag ${backendStatus === "Connected" ? "teal" : "amber"}`}>
              {backendStatus}
            </span>
          </div>

          <button
            className="primary-btn full-width"
            onClick={checkBackend}
          >
            <RefreshCw size={18} />
            Test Connection
          </button>

          <div className="info-box">
            <Lock size={19} />
            Authentication uses the fixed backend URL in authApi.js.
            Screening requests use the same URL; this field only affects the health check.
          </div>
        </Panel>
      </div>
    );
  }

  /* AUTHENTICATION LOADING */

  if (authLoading) {
    return (
      <div className="auth-loading-screen">
        <ShieldCheck size={55} />

        <RefreshCw size={25} className="auth-spinner" />

        <p>Checking your authentication session...</p>
      </div>
    );
  }

  if (!loggedIn) {
    return (
      <Login
        onLogin={handleLogin}
        message={authMessage}
      />
    );
  }

  /* MAIN WORKSPACE */

  return (
    <div className={`app-layout ${animations ? "" : "no-animation"}`}>

      {sidebarOpen && (
        <div
          className="overlay"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>

        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={29} />
          </div>

          <div>
            <h2>IdentityGuard<span>AI</span></h2>
            <p>IDENTITY INTELLIGENCE</p>
          </div>
        </div>

        <div className="workspace-label">COMMAND CENTER</div>

        <nav>
          {navigation.map(item => {
            const Icon = item.icon;

            return (
              <button
                key={item.name}
                className={`nav-item ${page === item.name ? "active" : ""}`}
                onClick={() => navigate(item.name)}
              >
                <Icon size={19} />
                <span>{item.name}</span>

                {page === item.name && (
                  <ChevronRight size={15} />
                )}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-card">
            <span className="live-dot" />
            <strong>Workspace Active</strong>

            <p>Identity screening platform</p>

            <div className="system-bars">
              {Array.from({ length: 20 }, (_, i) => (
                <i
                  key={i}
                  style={{
                    height: `${8 + (i * 13 % 24)}px`,
                    animationDelay: `${i * .09}s`
                  }}
                />
              ))}
            </div>
          </div>

          <button
            className="nav-item sidebar-logout"
            onClick={() => setLogoutOpen(true)}
          >
            <LogOut size={19} />
            Sign Out
          </button>

          <small>IDENTITYGUARD AI · V3.0</small>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">

          <div className="topbar-left">
            <button
              className="icon-btn mobile-menu"
              aria-label="Open navigation"
              onClick={() => setSidebarOpen(true)}
            >
              <Menu />
            </button>

            <div>
              <div className="breadcrumb">
                Workspace <ChevronRight size={13} /> {page}
              </div>

              <h2>{page}</h2>
            </div>
          </div>

          <div className="topbar-right">

            <span className="live-status">
              <span className="live-dot" />
              Workspace Online
            </span>

            <div className="notification-wrap">
              <button
                className="icon-btn notification-btn"
                aria-label="Notifications"
                onClick={() => {
                  setNotifications(!notifications);
                  setProfileOpen(false);
                }}
              >
                <Bell size={21} />
              </button>

              {notifications && (
                <div className="notification-popover">
                  <strong>Notifications</strong>
                  <p>No new notifications.</p>
                </div>
              )}
            </div>

            <div className="profile-dropdown-wrap" ref={profileMenuRef}>
              <button
                className="profile-trigger"
                aria-expanded={profileOpen}
                aria-label="Open profile menu"
                onClick={() => {
                  setProfileOpen(!profileOpen);
                  setNotifications(false);
                }}
              >
                <div className="avatar">
                  {username.slice(0, 2).toUpperCase()}
                </div>

                <div className="profile-info">
                  <strong>{username}</strong>
                  <small>Operator</small>
                </div>

                <ChevronDown
                  size={16}
                  className={`dropdown-arrow ${profileOpen ? "open" : ""}`}
                />
              </button>

              {profileOpen && (
                <div className="profile-dropdown">
                  <div className="dropdown-user">
                    <strong>{username}</strong>
                    <small>{profile.email}</small>
                  </div>

                  <button onClick={() => navigate("My Profile")}>
                    <User size={18} />
                    My Profile
                  </button>

                  <button onClick={() => navigate("Settings")}>
                    <Settings size={18} />
                    Account Settings
                  </button>

                  <div className="dropdown-divider" />

                  <button
                    className="dropdown-logout"
                    onClick={() => {
                      setProfileOpen(false);
                      setLogoutOpen(true);
                    }}
                  >
                    <LogOut size={18} />
                    Sign Out
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        <div className="page-content" key={page}>

          {page === "Dashboard" && renderDashboard()}
          {page === "Document Screening" && renderDocument()}
          {page === "OCR Extraction" && renderOCR()}
          {page === "Face Verification" && renderFace()}
          {page === "Risk Assessment" && renderRisk()}
          {page === "Screening History" && renderHistory()}
          {page === "My Profile" && renderProfile()}
          {page === "Settings" && renderSettings()}

          <footer>
            <ShieldCheck size={15} />
            IdentityGuard AI
            <span>·</span>
            AI-Based Fake Identity and Document Screening System
          </footer>
        </div>
      </main>

      {/* CAMERA MODAL */}

      {cameraOpen && (
        <LiveCamera
          onClose={() => setCameraOpen(false)}
          onCapture={file => {
            setSelfie(file);
            setCameraOpen(false);
            setNotice("Selfie captured successfully.");
          }}
        />
      )}

      {/* LOGOUT CONFIRMATION */}

      {logoutOpen && (
        <div className="modal-backdrop">
          <div
            className="logout-modal"
            role="dialog"
            aria-modal="true"
            aria-label="Confirm sign out"
          >
            <div className="logout-symbol">
              <LogOut size={34} />
            </div>

            <h2>Leaving Workspace?</h2>

            <p>
              Are you sure you want to sign out?
              Selected files and on-screen results will be cleared.
              Your saved account details and screenings will remain in the database.
            </p>

            <div className="logout-actions">
              <button
                className="secondary-btn"
                disabled={loggingOut}
                onClick={() => setLogoutOpen(false)}
              >
                Stay Here
              </button>

              <button
                className="logout-btn"
                disabled={loggingOut || profileSaving}
                onClick={handleLogout}
              >
                <LogOut size={18} />

                {loggingOut ? "Signing Out..." : "Sign Out"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* SCREENING PROGRESS MODAL */}

      {scanning && (
        <div className="modal-backdrop">
          <div className="scan-modal">

            <div className="scanner-visual">
              <FileSearch size={85} strokeWidth={1} />

              <div className="scan-line" />
            </div>

            <div className="eyebrow">
              SCREENING IN PROGRESS
            </div>

            <h2>Analyzing Document</h2>

            <p>
              Running preprocessing, OCR and tampering analysis
              on the backend.
            </p>

            <RefreshCw size={24} className="auth-spinner" />
          </div>
        </div>
      )}

      {/* TOAST NOTIFICATION */}

      {notice && (
        <div className="toast" role="status">
          <Activity size={22} />

          <p>{notice}</p>

          <button
            className="icon-btn"
            aria-label="Dismiss notification"
            onClick={() => setNotice("")}
          >
            <X size={18} />
          </button>
        </div>
      )}

    </div>
  );
}

export default App;