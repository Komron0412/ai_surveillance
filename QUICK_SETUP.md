# Quick Setup: Getting Your Service Account JSON File

## ⚠️ You Need a JSON File, Not Just a Key!

If Google gave you just a key string (like `AIzaSyABC123...`), that's an **API Key** which won't work. You need a **Service Account JSON file**.

## Quick Steps to Get JSON File:

### 1. Go to Google Cloud Console
👉 [https://console.cloud.google.com/](https://console.cloud.google.com/)

### 2. Create/Select Project
- Click project dropdown → "New Project" (or select existing)

### 3. Enable APIs
- Go to "APIs & Services" > "Library"
- Enable: **Google Sheets API**
- Enable: **Google Drive API**

### 4. Create Service Account
- Go to "APIs & Services" > "Credentials"
- Click **"Service Accounts"** in left sidebar (or "Create Credentials" > "Service Account")
- Click **"Create Service Account"**
- Name it: `attendance-service`
- Click **"Create and Continue"**
- Skip optional steps → Click **"Done"**

### 5. Download JSON Key
- Click on your service account email
- Go to **"Keys"** tab
- Click **"Add Key"** → **"Create new key"**
- Select **"JSON"** (NOT P12!)
- Click **"Create"**
- **JSON file downloads automatically** ✅

### 6. Use the JSON File

**Option A: Save as file**
```
Save to: credentials/service_account.json
```

**Option B: Copy JSON content**
1. Open the downloaded JSON file
2. Copy ALL content (starts with `{` and ends with `}`)
3. Paste in the UI "Google Credentials" field

## What the JSON Should Look Like:

```json
{
  "type": "service_account",
  "project_id": "your-project-id",
  "private_key_id": "...",
  "private_key": "-----BEGIN PRIVATE KEY-----\n...\n-----END PRIVATE KEY-----\n",
  "client_email": "attendance-service@your-project-id.iam.gserviceaccount.com",
  ...
}
```

## Still Having Issues?

- ❌ **Got API key?** → Create Service Account instead (Step 4)
- ❌ **No JSON download?** → Make sure you selected "JSON" format, not "P12"
- ❌ **File won't open?** → It's a text file, open with any text editor
- ✅ **Got JSON file?** → You're ready! Use Option A or B above

