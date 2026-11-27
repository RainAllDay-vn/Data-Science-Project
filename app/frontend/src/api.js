// All communication with the backend lives here.
// The response format is defined in app/backend/app/models.py.

export async function getFunctions(prUrl) {
  let res;
  try {
    res = await fetch("/api/functions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pr_url: prUrl }),
    });
  } catch {
    throw new Error("Could not reach the backend. Is it running on port 8000?");
  }

  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = data?.detail;
    const message = typeof detail === "string" ? detail : `Server error (${res.status})`;
    throw new Error(message);
  }
  return data;
}
