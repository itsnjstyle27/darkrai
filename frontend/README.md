# Darkrai dashboard

React + TypeScript dashboard for the Darkrai FastAPI agent runtime.

```powershell
npm install
npm run dev
```

By default, the dashboard calls `http://localhost:8000/api/v1`. Set `VITE_API_BASE_URL` before `npm run dev` to point it at another API. The Experiments tab reads the latest measured report from `/experiments/benchmark/latest` and refreshes with the other runtime metrics.

Create a production bundle with `npm run build`.
