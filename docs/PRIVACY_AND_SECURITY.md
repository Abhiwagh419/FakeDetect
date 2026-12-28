# Privacy and security

This is a student project on free hosting. Do not upload sensitive or private pictures.

## What is processed and kept

| Where | What | How long |
|---|---|---|
| Your browser (IndexedDB) | Original image and full result, latest 30 | Until you delete it or clear site data |
| Your browser (localStorage) | Random client ID | Until you clear site data |
| Server database | Result, including EXIF and heatmap, for `analyze` and `report` | Until deleted or the server restarts |
| Server files | Image preview, heatmap, PDF | Newest `MAX_STORED_ANALYSES` (all, if 0), or until restart |

**Location data:** EXIF can include GPS coordinates. The app reads them, shows them and stores them with the result, and they can appear in the PDF. Remove metadata before uploading if that matters.

The app's own code sends images to no third-party AI service. They do pass through the hosting providers.

## Protections in place

- File extension, declared type, size, signature, pixel count and full decode are checked.
- File names are sanitised.
- Uploader-controlled text is escaped before it goes into a PDF. Before this fix, markup hidden in EXIF could make the server try to open its own files. `tests/test_report_security.py` covers it.
- Uploads are rate limited.
- `ALLOWED_ORIGINS` can restrict which websites may call the API from a browser.

## Known weaknesses

- No login. Anyone who learns a client ID can read that history.
- Browsers that block storage send no ID and share the common bucket on the server.
- The rate limit trusts the `X-Forwarded-For` header, which a caller can forge, and it resets on restart.
- CORS does not stop scripts that call the API directly.
- Server database rows are not pruned by age.
- No independent security review has been done.

## Reporting a problem

Open an issue on the GitHub repository. Do not include private images.
