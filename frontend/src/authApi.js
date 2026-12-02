// Requests are same-origin by default: vite.config.js proxies /api and /auth
// to the FastAPI backend in both `vite` and `vite preview`. This keeps the
// gallery images, fetches and the API on one origin, so there is no hardcoded
// host/port to get out of sync. Set VITE_API_URL to point at another host.
export const API_URL = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");
const TOKEN_KEY = "identityguard_token";

export function getToken() {
  return sessionStorage.getItem(TOKEN_KEY);
}

export function saveToken(token) {
  sessionStorage.setItem(TOKEN_KEY, token);
}

export function removeToken() {
  sessionStorage.removeItem(TOKEN_KEY);
}

async function request(path, method = "GET", body = null, authenticated = false) {
  const headers = {};
  const isFormData = body instanceof FormData;

  // For FormData the browser sets Content-Type (with the multipart boundary).
  if (!isFormData) {
    headers["Content-Type"] = "application/json";
  }

  if (authenticated) {
    const token = getToken();

    if (!token) {
      const error = new Error("Please log in again.");
      error.status = 401;
      throw error;
    }

    headers.Authorization = `Bearer ${token}`;
  }

  let response;

  try {
    response = await fetch(`${API_URL}${path}`, {
      method,
      headers,
      ...(body !== null ? {
        body: isFormData ? body : JSON.stringify(body)
      } : {})
    });
  } catch {
    throw new Error(
      "Cannot connect to backend. Make sure FastAPI is running."
    );
  }

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    let message = "Something went wrong.";

    if (typeof data.detail === "string") {
      message = data.detail;
    } else if (Array.isArray(data.detail)) {
      message = data.detail
        .map(item => item.msg)
        .join(", ");
    }

    const error = new Error(message);
    error.status = response.status;
    throw error;
  }

  return data;
}

export function registerUser(fullName, email, password) {
  return request("/auth/register", "POST", {
    full_name: fullName,
    email,
    password
  });
}

export async function loginUser(email, password) {
  const data = await request("/auth/login", "POST", {
    email,
    password
  });

  saveToken(data.access_token);
  return data.user;
}

export function getCurrentUser() {
  return request("/auth/me", "GET", null, true);
}

export function updateProfile(profile) {
  return request("/auth/profile", "PUT", {
    full_name: profile.name,
    phone: profile.phone,
    organization: profile.organization
  }, true);
}

export async function logoutUser() {
  try {
    if (getToken()) {
      await request("/auth/logout", "POST", null, true);
    }
  } finally {
    removeToken();
  }
}

/* SCREENING */

export function createScreening(file, documentType = "Identity Document") {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("document_type", documentType);

  return request("/api/v1/screenings", "POST", formData, true);
}

export function getScreeningHistory(limit = 100) {
  return request(`/api/v1/screenings?limit=${limit}`, "GET", null, true);
}

export function getScreeningStats() {
  return request("/api/v1/screenings/stats", "GET", null, true);
}

export function getScreening(screeningId) {
  return request(`/api/v1/screenings/${screeningId}`, "GET", null, true);
}

export function deleteScreening(screeningId) {
  return request(`/api/v1/screenings/${screeningId}`, "DELETE", null, true);
}

/**
 * The original image that was uploaded for one screening record.
 *
 * The endpoint resolves the file from the record itself, so the preview of a
 * record can never show another record's document. It is fetched with the
 * bearer token and turned into an object URL by the caller, because an <img>
 * tag cannot send an Authorization header.
 */
export async function getScreeningDocument(screeningId) {
  const token = getToken();

  if (!token) {
    const error = new Error("Please log in again.");
    error.status = 401;
    throw error;
  }

  let response;

  try {
    response = await fetch(`${API_URL}/api/v1/screenings/${screeningId}/document`, {
      headers: { Authorization: `Bearer ${token}` }
    });
  } catch {
    throw new Error("Cannot connect to backend to load the stored document.");
  }

  if (!response.ok) {
    const error = new Error("No stored image is available for this record.");
    error.status = response.status;
    throw error;
  }

  return response.blob();
}

/* SYNTHETIC SAMPLE DOCUMENTS (read-only, no personal data) */

export function getSamples() {
  return request("/api/v1/samples");
}

/** Absolute URL for a sample document, used by <img> previews. */
export function sampleFileUrl(sample) {
  return `${API_URL}${sample.url}`;
}

export async function getSampleFile(sample) {
  let response;

  try {
    response = await fetch(`${API_URL}${sample.url}`);
  } catch {
    throw new Error("Cannot connect to backend to load the sample document.");
  }

  if (!response.ok) {
    throw new Error("The sample document could not be loaded.");
  }

  const blob = await response.blob();

  return new File([blob], sample.file, {
    type: blob.type || "image/jpeg"
  });
}

export function verifyIdentity(document, video) {
  const form = new FormData();
  form.append("document", document);
  form.append("video", video);

  return request(
    "/api/v1/liveness/verify-identity",
    "POST",
    form,
    true
  );
}

export function verifySavedScreening(screeningId, video) {
  const form = new FormData();
  form.append("video", video);

  return request(
    `/api/v1/liveness/screenings/${screeningId}/verify`,
    "POST",
    form,
    true
  );
}
