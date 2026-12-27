# Deploying FakeDetect

Frontend on Vercel, backend on Google Cloud Run (Mumbai, asia-south1).
Commands are for Windows PowerShell.

## 1. Apply the update and check it locally
1. Extract the update zip into your project root and allow it to overwrite files.
2. Run the backend and frontend as usual, analyse one image, open History and download a report.
3. Commit and push:

       git add .
       git commit -m "Add deployment setup and per-browser history"
       git push

History saved by the old version will no longer appear (it has no owner). The data is not deleted.

## 2. Google Cloud setup (once)
1. Sign up at https://console.cloud.google.com and add billing. You need a Visa/Mastercard
   (RuPay is not listed) or UPI, which may ask for a Rs 500-1,000 prepayment.
2. In Billing > Budgets & alerts, create a small budget (e.g. Rs 100). It emails you; it does not stop spending.
3. Create a project and note its Project ID.
4. Install the gcloud CLI: https://cloud.google.com/sdk/docs/install
5. Run:

       gcloud auth login
       gcloud config set project YOUR_PROJECT_ID
       gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

## 3. Deploy the backend

    cd backend
    gcloud run deploy fakedetect-api --source . --region asia-south1 --memory 2Gi --cpu 1 --concurrency 4 --max-instances 1 --allow-unauthenticated

Answer Y if asked to create an Artifact Registry repository. The first build takes several minutes.

If it fails with a build permission error, get your project number and grant the builder role:

    gcloud projects describe YOUR_PROJECT_ID --format="value(projectNumber)"
    gcloud projects add-iam-policy-binding YOUR_PROJECT_ID --member=serviceAccount:PROJECT_NUMBER-compute@developer.gserviceaccount.com --role=roles/run.builder

Then deploy again. Open SERVICE_URL/api/health. You should see "status": "ok".

## 4. Deploy the frontend
1. Go to https://vercel.com, sign in with GitHub, Add New > Project, import your repo.
2. Set Root Directory to `frontend` (framework: Vite).
3. Add environment variable `VITE_API_URL` = your Cloud Run URL, with no slash at the end.
4. Deploy.

If you change VITE_API_URL later, redeploy: Vite reads it at build time.

## 5. Allow only your site to call the API from a browser

    gcloud run services update fakedetect-api --region asia-south1 --update-env-vars ALLOWED_ORIGINS=https://YOUR-APP.vercel.app

Use the production URL. Vercel preview URLs will be blocked. This is not a login: scripts can still call the API.

## 6. Check the live site
- Analyse a JPEG and a PNG, download the report, open History and Dashboard.
- Open the site in a private window: History must be empty.
- Try a large phone photo. Images above 16 MP are rejected.
- Logs if something fails: Cloud Run > fakedetect-api > Logs.

## Limits to know
- The server sleeps when idle, so the first request afterwards is slow. Open the site a few minutes before a demo.
- History is temporary. It is lost when the instance stops or you redeploy. Files are kept for the newest 10 analyses only.
- Free tier at 1 vCPU / 2 GiB is about 50 hours of request time a month. Container image storage above 0.5 GB is billed separately.
- A free-trial account stops resources when the trial ends (90 days) unless you upgrade to a paid account.

## No card? Demo from your laptop
1. `python app.py` in backend.
2. Install cloudflared, then run `cloudflared tunnel --url http://localhost:5000`.
3. Put the https://....trycloudflare.com URL in Vercel's VITE_API_URL and redeploy.

The URL changes every time the tunnel restarts, and your laptop must stay on.
