import { cookies } from "next/headers";
import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

type RouteContext = { params: Promise<{ path: string[] }> };

const SESSION_ID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

function isAllowedRoute(method: string, parts: string[]) {
  if (method === "GET" && (parts.join("/") === "health" || parts.join("/") === "scenarios")) return true;
  if (method === "POST" && parts.length === 1 && parts[0] === "sessions") return true;
  if (parts[0] !== "sessions" || !parts[1] || !SESSION_ID_PATTERN.test(parts[1])) return false;
  const tail = parts.slice(2).join("/");
  if (method === "GET" && ["", "events", "result", "report", "report/share"].includes(tail)) return true;
  if (method === "POST" && ["actions", "report/recap"].includes(tail)) return true;
  return false;
}

async function handle(request: NextRequest, context: RouteContext) {
  const { path } = await context.params;
  const parts = (path ?? []).filter(Boolean);
  if (!isAllowedRoute(request.method, parts)) {
    return NextResponse.json({ detail: "Route not found." }, { status: 404 });
  }

  const backend = (process.env.SURVIVE_SOMEHOW_BACKEND_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
  const encodedPath = parts.map((part) => encodeURIComponent(part)).join("/");
  const upstreamUrl = `${backend}/${encodedPath}${request.nextUrl.search}`;
  const headers = new Headers({ Accept: "application/json" });
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("Content-Type", contentType);
  const idempotencyKey = request.headers.get("Idempotency-Key");
  if (idempotencyKey) headers.set("Idempotency-Key", idempotencyKey);

  const cookieStore = await cookies();
  const sessionId = parts[0] === "sessions" && SESSION_ID_PATTERN.test(parts[1] ?? "") ? parts[1] : null;
  const guestCookieName = sessionId ? `ss_guest_${sessionId}` : null;
  if (sessionId && guestCookieName) {
    const guestToken = cookieStore.get(guestCookieName)?.value;
    if (!guestToken) {
      return NextResponse.json({ detail: "Game session not found." }, { status: 404 });
    }
    headers.set("X-Guest-Token", guestToken);
  }

  const body = request.method === "POST" ? await request.text() : undefined;
  let upstream: Response;
  try {
    upstream = await fetch(upstreamUrl, {
      method: request.method,
      headers,
      body,
      cache: "no-store",
      redirect: "manual"
    });
  } catch {
    return NextResponse.json(
      { detail: "The game server is unavailable. Start the backend and retry." },
      { status: 503 }
    );
  }

  const raw = await upstream.text();
  let responseBody: unknown = raw;
  let isJson = false;
  try {
    responseBody = raw ? JSON.parse(raw) : null;
    isJson = true;
  } catch {
    // Preserve upstream text for unexpected proxy-safe responses.
  }

  if (request.method === "POST" && parts.join("/") === "sessions" && upstream.status === 201) {
    const created = responseBody as Record<string, unknown> | null;
    const token = created && typeof created.guest_token === "string" ? created.guest_token : null;
    const createdId = created && typeof created.session_id === "string" ? created.session_id : null;
    if (!token || !createdId || !SESSION_ID_PATTERN.test(createdId)) {
      return NextResponse.json({ detail: "The backend returned an invalid session credential." }, { status: 502 });
    }
    const publicPayload = { ...created };
    delete publicPayload.guest_token;
    const response = NextResponse.json(publicPayload, { status: 201 });
    response.cookies.set(`ss_guest_${createdId}`, token, {
      httpOnly: true,
      secure: process.env.NODE_ENV === "production",
      sameSite: "lax",
      path: `/api/backend/sessions/${createdId}`,
      maxAge: 60 * 60 * 24 * 30
    });
    response.headers.set("Cache-Control", "no-store");
    return response;
  }

  const responseHeaders = new Headers();
  responseHeaders.set("Cache-Control", "no-store");
  responseHeaders.set("Content-Type", upstream.headers.get("content-type") || (isJson ? "application/json" : "text/plain; charset=utf-8"));
  for (const name of ["Retry-After", "X-Idempotent-Replay"]) {
    const value = upstream.headers.get(name);
    if (value) responseHeaders.set(name, value);
  }

  return new NextResponse(isJson ? JSON.stringify(responseBody) : raw, {
    status: upstream.status,
    headers: responseHeaders
  });
}

export const GET = handle;
export const POST = handle;
