# FakeDetect frontend

React 19 + Vite + Tailwind CSS v4. Talks to the Flask backend in `../backend`.

```bash
npm install
npm run dev      # http://localhost:5173
npm run build
npm run lint
```

The backend URL comes from `VITE_API_URL` (copy `.env.example` to `.env`). It defaults to `http://localhost:5000`.

Pages: Dashboard, Analyze, History, Reports, Model. All API calls live in `src/services/api.js`.
