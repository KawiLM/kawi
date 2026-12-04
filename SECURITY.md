# Kebijakan Keamanan

## Melaporkan kerentanan

Jika kamu menemukan kerentanan atau masalah keamanan di repositori ini, jangan buat issue publik. Laporkan melalui [GitHub Security Advisories](https://github.com/aryasep-a/kawi/security/advisories) (tab "Security" → "Report a vulnerability") atau hubungi pemilik repositori secara langsung. Kami akan merespons dan memberi perbaikan sesegera mungkin.

## Aturan token dan kredensial

- Token Hugging Face (`HF_TOKEN`) dan kredensial Kaggle **tidak boleh** masuk ke git, issue, log CI, atau dataset publik apa pun.
- Token HF untuk kernel Kaggle dibaca dari **Kaggle Secrets** (tambahkan secret bernama `HF_TOKEN` di Kaggle → Settings → Secrets). Workflow tidak lagi membuat dataset `kawi-creds` berisi token.
- Kredensial Kaggle untuk GitHub Actions hanya disimpan sebagai GitHub Secrets (`KAGGLE_USERNAME`, `KAGGLE_API_TOKEN`).
- Jika sebuah token terlanjur bocor, anggap kompromi: cabut (revoke) token tersebut di dashboard HF/Kaggle dan buat yang baru sebelum mengganti secret.
