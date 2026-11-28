const API_URL = "http://127.0.0.1:8000";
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