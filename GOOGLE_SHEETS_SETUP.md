# Google Sheets Setup Guide

This guide will help you set up Google Sheets API access for the attendance system.

## Prerequisites

- A Google account
- Access to Google Cloud Console

## Step 1: Create a Google Cloud Project

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Click on the project dropdown at the top
3. Click **"New Project"**
4. Enter a project name (e.g., "AI Surveillance Attendance")
5. Click **"Create"**
6. Wait for the project to be created and select it

## Step 2: Enable Required APIs

1. In the Google Cloud Console, go to **"APIs & Services" > "Library"**
2. Search for **"Google Sheets API"** and click on it
3. Click **"Enable"**
4. Go back to the library
5. Search for **"Google Drive API"** and click on it
6. Click **"Enable"**

## Step 3: Create Service Account

1. Go to **"APIs & Services" > "Credentials"**
2. Click **"Create Credentials"** at the top
3. Select **"Service Account"**
4. Fill in the details:
   - **Service account name**: `attendance-service` (or any name you prefer)
   - **Service account ID**: Auto-generated (you can change it)
   - **Description**: "Service account for attendance system"
5. Click **"Create and Continue"**
6. Skip the optional steps (Grant access, Grant users access) and click **"Done"**

## Step 4: Create and Download Service Account Key

1. In the **"Credentials"** page, find your newly created service account
2. Click on the service account email
3. Go to the **"Keys"** tab
4. Click **"Add Key" > "Create new key"**
5. Select **"JSON"** format
6. Click **"Create"**
7. A JSON file will be downloaded automatically - **SAVE THIS FILE SECURELY!**

## Step 5: Configure Service Account Permissions

### Option A: Use the JSON file directly (Recommended for development)

1. Save the downloaded JSON file to your project:
   ```
   credentials/service_account.json
   ```

2. The system will automatically use this file if it exists.

### Option B: Use JSON string in the UI (For production/cloud deployment)

1. Open the downloaded JSON file in a text editor
2. Copy the entire JSON content
3. Paste it into the "Google Credentials" textarea in the attendance UI

## Step 6: Share Google Sheet with Service Account

**Important:** When you create a Google Sheet, you need to share it with your service account email.

1. After creating a Google Sheet (via the app or manually)
2. Click the **"Share"** button in Google Sheets
3. Add the service account email (found in the JSON file under `client_email`)
4. Give it **"Editor"** permissions
5. Click **"Send"**

**Example service account email format:**
```
attendance-service@your-project-id.iam.gserviceaccount.com
```

## Step 7: Get Google Sheet ID

1. Open your Google Sheet
2. Look at the URL:
   ```
   https://docs.google.com/spreadsheets/d/SHEET_ID_HERE/edit
   ```
3. Copy the `SHEET_ID_HERE` part - this is your Spreadsheet ID

## Step 8: Test the Setup

1. Start your application
2. Go to the Attendance page
3. Paste your service account JSON in the credentials field
4. Click **"Create Google Sheet Template"**
5. If successful, a new Google Sheet will be created and opened

## Troubleshooting

### Error: "No valid Google credentials found"
- Make sure the JSON credentials are valid
- Check that the file path is correct (if using file method)
- Verify the JSON is properly formatted

### Error: "Permission denied" or "Access denied"
- Make sure you've shared the Google Sheet with the service account email
- Verify the service account has Editor permissions
- Check that Google Sheets API and Drive API are enabled

### Error: "API not enabled"
- Go to Google Cloud Console > APIs & Services > Library
- Enable Google Sheets API
- Enable Google Drive API

### Images not appearing in Google Sheets
- Check that Google Drive API is enabled
- Verify the service account has permission to upload to Drive
- Check browser console for errors

## Security Best Practices

1. **Never commit credentials to Git**
   - Add `credentials/` to `.gitignore`
   - Use environment variables for production

2. **Restrict API access**
   - Only enable APIs you need
   - Use service account with minimal permissions

3. **Rotate credentials regularly**
   - Create new keys periodically
   - Revoke old keys

4. **Use environment variables (Production)**
   ```bash
   export GOOGLE_CREDENTIALS='{"type":"service_account",...}'
   ```

## Quick Start Checklist

- [ ] Created Google Cloud Project
- [ ] Enabled Google Sheets API
- [ ] Enabled Google Drive API
- [ ] Created Service Account
- [ ] Downloaded JSON credentials
- [ ] Saved credentials to `credentials/service_account.json` OR ready to paste in UI
- [ ] Tested creating a Google Sheet template

## Example Service Account JSON Structure

```json
{
  "type": "service_account",
  "project_id": "your-project-id",
  "private_key_id": "key-id",
  "private_key": "-----BEGIN PRIVATE KEY-----\n...\n-----END PRIVATE KEY-----\n",
  "client_email": "attendance-service@your-project-id.iam.gserviceaccount.com",
  "client_id": "123456789",
  "auth_uri": "https://accounts.google.com/o/oauth2/auth",
  "token_uri": "https://oauth2.googleapis.com/token",
  "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
  "client_x509_cert_url": "https://www.googleapis.com/robot/v1/metadata/x509/..."
}
```

## Need Help?

If you encounter issues:
1. Check the browser console for errors
2. Check server logs for detailed error messages
3. Verify all steps above are completed
4. Ensure APIs are enabled and credentials are valid

