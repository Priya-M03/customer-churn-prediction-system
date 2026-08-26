# ChurnPredict AI — Customer Intelligence Platform

A modern, enterprise-style frontend for an AI-based customer churn prediction and
retention platform. Built with **React 18 + TypeScript + Tailwind CSS + React Router +
Recharts + Lucide**, backed by a centralized mock service layer that's designed to be
swapped for a real REST/ML backend with minimal changes.

## Getting started

This project's dependencies could not be installed in the sandbox that generated it
(no network access), so **all source files are hand-written and syntax-validated, but
have not been build-tested with the real toolchain.** Run these commands on your own
machine to install and launch it:

```bash
npm install
npm run dev
```

Then open the printed local URL (typically `http://localhost:5173`). Log in with any
email and a password of at least 4 characters — it's running on mock data.

## What's included

- **Auth**: Login & Signup with validation, password visibility toggle, password
  strength meter, loading/error states.
- **Dashboard**: clickable KPI cards, quick actions, live customer search, an
  interactive risk-distribution donut and prediction-trend chart (click a slice/bar to
  jump to filtered results), recent predictions, AI insights, and customer segments.
- **New Prediction**: tabbed Individual Prediction form (sectioned: customer info,
  subscription, services, financial, behavior) and a CSV Upload flow with real
  drag-and-drop, simulated validation, dataset summary, CSV preview, a staged "Running
  AI model…" progress UI, and a results summary with CSV download.
- **Prediction Results / History**: sortable, searchable, paginated tables with export.
- **Search Customer**: filter by risk, contract, and churn status; state is reflected
  in the URL so links from the dashboard/header land pre-filtered.
- **Customer Details**: full profile (info, subscription, services, financial,
  behavior), churn-risk analysis with driver bars, retention priority score, and a
  "Send Offer" confirmation modal.
- **Retention Center**: KPIs (At Risk, Offers Sent, Offers Accepted, Churn Prevented,
  Revenue Saved in ₹), per-customer recommended actions, and offer-sending.
- **Analysis & Insights**: churn rate by contract, tenure, payment method, internet
  service, satisfaction, monthly charges, and over time — bars are clickable.
- **Profile**: update account details, change password (mocked).
- **Global search / command palette** (`Ctrl/Cmd + K`) with recent & suggested
  searches, notification dropdown, responsive sidebar (collapsible on desktop, drawer
  on mobile), skeleton loaders, and empty/error states throughout.

## Connecting your real ML backend

Every page calls functions from `src/services/*` — never `fetch` directly. To go live:

1. Set `VITE_API_BASE_URL` in a `.env` file (see `src/services/api.ts`).
2. Flip `USE_MOCKS` to `false` in `src/services/api.ts`.
3. Implement the real calls in each `src/services/*.ts` file against the endpoints
   already sketched in `ENDPOINTS` (e.g. `POST /api/predict`, `POST /api/predict/csv`,
   `GET /api/customers/search`, etc.) — the page components and their prop shapes
   (`src/types/index.ts`) won't need to change if the response shapes match.

## Project structure

```
src/
├── components/   layout, common, dashboard, customers, prediction, charts
├── pages/        auth, dashboard, prediction, customers, retention, analytics, profile
├── services/     centralized API layer (mock now, real later)
├── data/         seeded mock customer dataset (240 records)
├── hooks/        useAuth, useToast
├── types/        shared TypeScript interfaces
├── utils/        formatting helpers
└── routes/       ProtectedRoute
```

## Design language

Soft indigo/violet primary, muted secondary blue, soft green/amber/red for
success/warning/danger, off-white background, white cards, subtle borders and shadows,
Sora for display type + Inter for body text — tuned to read as a calm, premium SaaS
analytics product rather than a template dashboard.
