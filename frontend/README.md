# Survive, Somehow — Web Client

The browser client is built with the Next.js App Router, React, and TypeScript. It presents the scenario catalogue, run setup, live game session, and final survival report. Game rules and state transitions remain in the Python backend.

## Development

From this directory:

```bash
npm install
cp .env.example .env.local
npm run dev
```

The app runs at `http://localhost:3000`. The backend should be running at `http://127.0.0.1:8000`, or set `SURVIVE_SOMEHOW_BACKEND_URL` in `.env.local` to another server-side backend URL.

The browser calls the same-origin `/api/backend/*` proxy. The proxy forwards requests to FastAPI and keeps each session's guest token in an HTTP-only cookie. The backend URL and OpenAI credentials are server-side settings; neither should be exposed through a `NEXT_PUBLIC_*` variable.

## Scripts

```bash
npm run dev       # local development
npm run typecheck # TypeScript check
npm run build     # production build
npm run start     # serve the production build
```
